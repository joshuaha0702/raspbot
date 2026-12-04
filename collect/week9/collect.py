#!/usr/bin/env python3
"""
Raspbot V2 모방학습 데이터 수집 (터미널 실행용)

실행:  python3 collect.py
       로봇에 SSH로 접속한 터미널, 또는 Jupyter Lab의 File → New → Terminal 에서 실행합니다.
       (Jupyter 노트북 셀에서 !python 으로 실행하면 키 입력을 받을 수 없습니다.)

키 (터미널 창에 포커스가 있어야 함, 한/영 상태 무관)
  W / ↑ 전진    A / ← 좌회전    D / → 우회전     (누르고 있는 동안만 움직이고, 떼면 정지)
  R 녹화 시작    E 저장           X 버리기
  Space / ESC 비상정지            Enter 비상정지 해제
  Q 종료         Ctrl+C 즉시 종료 (저장 안 된 바퀴는 버려짐)

저장: laps/lap_001.npz, lap_002.npz ...  (바퀴 하나당 파일 하나)
  frames      (T, 3, 32, 32) uint8   RGB 이미지
  actions     (T,)           int64   0 전진, 1 우회전, 2 좌회전, 3 정지
  timestamps  (T,)           float64 첫 샘플 기준 시각 [s]
  config      문자열(JSON)            수집 당시 설정
"""
import os, sys, glob, json, time, signal, select, termios, tty, codecs, threading, collections
import numpy as np
import cv2

# ================= 설정 (필요하면 여기만 수정) =================
# ※ CONTROL_HZ, IMG_W/IMG_H, 카메라 각도, 바퀴 속도는 나중에 자율주행(배포) 때도 똑같이 써야 합니다.
CONTROL_HZ = 10                  # 메인 루프 주파수 [Hz]

CAMERA_INDEX = 0                 # 카메라 번호 (/dev/video0 → 0)
CAM_W, CAM_H, CAM_FPS = 640, 480, 30  # 카메라 지원 모드; 저장 이미지는 기존 크기로 축소
CAMERA_PAN = 90                  # 좌우 서보 각도 (0~180, 90 = 정면)
CAMERA_TILT = 25                 # 상하 서보 각도 (0~110)

IMG_W, IMG_H = 32, 32            # 저장 이미지 크기
STACK = 5                        # 학습 때 쌓을 프레임 수 (저장 시 출발 직전 이력 보존에만 사용)

SPEED_FORWARD = 60               # 전진: 네 바퀴 속도 (-255 ~ 255)
TURN_OUTER = 60                  # 회전: 바깥쪽 바퀴
TURN_INNER = 0                   # 회전: 안쪽 바퀴 (음수 = 제자리 회전에 가까움, 0 = 안쪽 정지, 양수 = 완만한 곡선)

# 터미널은 "키를 뗐다"는 신호가 없으므로, 키 자동 반복이 끊기는 것으로 뗀 것을 판단합니다.
REPEAT_TIMEOUT_S = 0.2           # 자동 반복이 이 시간 동안 안 오면 키를 뗀 것(또는 통신 두절)으로 보고 정지 [s]
FIRST_REPEAT_GRACE_S = 0.7       # 처음 누른 뒤 자동 반복이 시작되기까지 기다리는 시간 [s]
CAMERA_STALE_S = 0.5             # 카메라 프레임이 이 시간보다 오래되면 정지 [s]

DATA_DIR = "laps"                # 저장 폴더 (실행 위치 기준)
TARGET_SAMPLES = 5000            # 목표 샘플 수 (진행률 표시용)
# ================================================================

FORWARD, RIGHT, LEFT, STOP = 0, 1, 2, 3                  # 행동 번호 (슬라이드 순서)
ACTION_NAMES = ["전진", "우회전", "좌회전", "정지"]
PERIOD = 1.0 / CONTROL_HZ
MOVE_KEYS = {"w": FORWARD, "d": RIGHT, "a": LEFT}


def now():
    """단조 증가 시계 [s]. 시스템 시각이 바뀌어도(NTP 동기화 등) 거꾸로 가지 않음"""
    return time.monotonic()


# ---------------------------------------------------------------- 전처리 · 행동
def preprocess(frame_bgr):
    """카메라 프레임 (H, W, 3) BGR  →  (3, IMG_H, IMG_W) RGB uint8.  배포 때도 이 함수를 그대로 사용"""
    img = cv2.resize(frame_bgr, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def wheel_speeds(action):
    """행동 → (왼쪽 바퀴 속도, 오른쪽 바퀴 속도).  배포 때도 이 함수를 그대로 사용"""
    if action == FORWARD:
        return SPEED_FORWARD, SPEED_FORWARD
    if action == RIGHT:
        return TURN_OUTER, TURN_INNER        # 오른쪽으로 돌 때는 왼쪽 바퀴가 바깥쪽
    if action == LEFT:
        return TURN_INNER, TURN_OUTER
    return 0, 0


# ---------------------------------------------------------------- 하드웨어
class Robot:
    """Raspbot V2 모터 · 카메라 서보.  모터 0, 1 = 왼쪽 / 2, 3 = 오른쪽"""

    def __init__(self):
        from Raspbot_Lib import Raspbot
        self.bot = Raspbot()
        self.stop()

    def set_wheels(self, left, right):
        left = int(max(-255, min(255, left)))
        right = int(max(-255, min(255, right)))
        self.bot.Ctrl_Muto(0, left)
        self.bot.Ctrl_Muto(1, left)
        self.bot.Ctrl_Muto(2, right)
        self.bot.Ctrl_Muto(3, right)

    def stop(self):
        for _ in range(2):                   # 통신 오류 대비 두 번 전송
            try:
                self.set_wheels(0, 0)
            except Exception:
                pass

    def set_camera(self, pan, tilt):
        self.bot.Ctrl_Servo(1, int(max(0, min(180, pan))))
        self.bot.Ctrl_Servo(2, int(max(0, min(110, tilt))))


class Camera:
    """카메라 스레드: 카메라를 계속 읽어 가장 최근 프레임 한 장만 보관"""

    def __init__(self):
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError("카메라를 열 수 없습니다. CAMERA_INDEX 값과, 다른 프로그램(노트북 커널 등)이 "
                               "카메라를 쓰고 있지 않은지 확인하세요.")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 4)
        actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
        fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        actual_format = "".join(chr((fourcc >> (8 * i)) & 0xff) for i in range(4))
        actual_buffers = self.cap.get(cv2.CAP_PROP_BUFFERSIZE)
        print(f"카메라 모드: {actual_w}x{actual_h} {actual_format} "
              f"설정 {actual_fps:g}fps / 버퍼 {actual_buffers:g} (실제 수신 FPS와 별개)")
        if (actual_w, actual_h, actual_format) != (CAM_W, CAM_H, "MJPG") or actual_fps < CAM_FPS - 0.5:
            print("[경고] 요청한 카메라 모드가 적용되지 않았습니다.")
        self.lock = threading.Lock()
        self.frame, self.t = None, 0.0
        self.running = True
        self.thread = threading.Thread(target=self._loop, name="camera", daemon=True)
        self.thread.start()
        t_end = now() + 3.0
        while self.latest()[0] is None and now() < t_end:
            time.sleep(0.05)
        if self.latest()[0] is None:
            self.close()
            raise RuntimeError("카메라는 열렸지만 영상이 들어오지 않습니다. CAMERA_INDEX 값을 확인하세요.")

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.t = frame, now()
            else:
                time.sleep(0.01)

    def latest(self):
        with self.lock:
            return self.frame, self.t

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


# ---------------------------------------------------------------- 키 입력
class KeyState:
    """누르고 있는 이동 키 + 워치독. 터미널에는 '뗌' 신호가 없어서 자동 반복이 끊기면 뗀 것으로 판단"""

    def __init__(self):
        self.held = {}   # key → {"t_press", "t_last", "repeated"}

    def press(self, key, t):
        k = self.held.get(key)
        if k is None:
            self.held[key] = {"t_press": t, "t_last": t, "repeated": False}
        else:                                 # 이미 누르고 있는 키가 또 들어옴 = 자동 반복
            k["t_last"] = t
            k["repeated"] = True

    def release_all(self):
        self.held.clear()

    def current_action(self, t):
        """(현재 행동, 첫 반복을 못 받고 끊긴 키가 있었는지). 가장 마지막에 누른 키가 우선"""
        no_repeat = False
        for key, k in list(self.held.items()):
            limit = REPEAT_TIMEOUT_S if k["repeated"] else FIRST_REPEAT_GRACE_S
            if t - k["t_last"] > limit:
                no_repeat |= not k["repeated"]
                del self.held[key]
        if not self.held:
            return STOP, no_repeat
        key = max(self.held, key=lambda c: self.held[c]["t_press"])
        return MOVE_KEYS[key], no_repeat


# 글자 → 명령 (대문자, 한글 자판 입력도 같은 키로 처리)
CHAR_KEYS = {"w": "w", "a": "a", "d": "d", "r": "r", "e": "e", "x": "x", "q": "q",
             "ㅈ": "w", "ㅁ": "a", "ㅇ": "d", "ㄱ": "r", "ㄷ": "e", "ㅌ": "x", "ㅂ": "q",
             " ": "space", "\n": "enter", "\r": "enter"}
ARROW_KEYS = {"A": "w", "C": "d", "D": "a"}          # ↑ → ←  (↓는 사용 안 함)


class Terminal:
    """터미널을 '한 글자씩 즉시 읽기' 모드로 바꾸고, 도착한 키를 시각과 함께 돌려줌.
    cbreak 모드라 Ctrl+C는 그대로 KeyboardInterrupt로 동작합니다."""

    def __init__(self):
        if not sys.stdin.isatty():
            raise RuntimeError("터미널에서 실행하세요 (SSH 또는 Jupyter Lab Terminal). "
                               "노트북 셀의 !python 으로는 키 입력을 받을 수 없습니다.")
        self.fd = sys.stdin.fileno()
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="ignore")

    def __enter__(self):
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)                       # 줄 단위 입력 끄기, 화면 표시(echo) 끄기
        return self

    def __exit__(self, *exc):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)   # 터미널 원래대로
        return False

    def read_keys(self, timeout):
        """timeout초 동안 기다리며 들어온 키 목록 [(이름, 도착 시각)]. 입력이 끝나면(EOF) EOFError"""
        r, _, _ = select.select([self.fd], [], [], max(0.0, timeout))
        if not r:
            return []
        t = now()
        data = os.read(self.fd, 1024)
        if not data:
            raise EOFError
        return [(k, t) for k in self._parse(self.decoder.decode(data))]

    @staticmethod
    def _parse(text):
        keys, i = [], 0
        while i < len(text):
            c = text[i]
            if c == "\x1b":                          # ESC 또는 방향키 같은 특수키 시퀀스
                if i + 1 < len(text) and text[i + 1] in "[O":
                    j = i + 2
                    while j < len(text) and not ("@" <= text[j] <= "~"):
                        j += 1
                    if j < len(text) and text[j] in ARROW_KEYS:
                        keys.append(ARROW_KEYS[text[j]])
                    i = j + 1
                else:
                    keys.append("esc")
                    i += 1
                continue
            k = CHAR_KEYS.get(c.lower())
            if k:
                keys.append(k)
            i += 1
        return keys


# ---------------------------------------------------------------- 녹화 · 저장
class Recorder:
    def __init__(self):
        os.makedirs(DATA_DIR, exist_ok=True)
        self.recording = False
        self.frames, self.actions, self.times = [], [], []
        self.lap_moving, self.lap_t0 = 0, 0.0
        self.next_index, self.saved_laps, self.saved_moving = 1, 0, 0
        for p in sorted(glob.glob(os.path.join(DATA_DIR, "lap_*.npz"))):   # 번호 이어 붙이기 + 누적 개수
            try:
                self.next_index = max(self.next_index, int(os.path.basename(p)[4:7]) + 1)
                with np.load(p) as d:
                    self.saved_moving += int((d["actions"] != STOP).sum())
                self.saved_laps += 1
            except Exception:
                pass
        self.config = dict(control_hz=CONTROL_HZ, img_w=IMG_W, img_h=IMG_H,
                           camera_pan=CAMERA_PAN, camera_tilt=CAMERA_TILT,
                           speed_forward=SPEED_FORWARD, turn_outer=TURN_OUTER, turn_inner=TURN_INNER,
                           action_names=["forward", "right", "left", "stop"])

    @property
    def unsaved(self):
        return len(self.actions)

    def start(self, t):
        self.frames, self.actions, self.times = [], [], []
        self.lap_moving, self.lap_t0 = 0, t
        self.recording = True

    def add(self, state, action, t):
        self.frames.append(state)
        self.actions.append(action)
        self.times.append(t - self.lap_t0)
        if action != STOP:
            self.lap_moving += 1

    def _take(self):
        buf = (self.frames, self.actions, self.times)
        self.frames, self.actions, self.times = [], [], []
        self.recording, self.lap_moving = False, 0
        return buf

    def discard(self):
        return len(self._take()[1])

    def save(self):
        """저장한 경로와 메시지. 저장할 것이 없으면 경로는 None"""
        frames, actions, times = self._take()
        if not actions:
            return None, "저장할 데이터가 없습니다 (R로 녹화를 먼저 시작하세요)"
        a = np.asarray(actions, dtype=np.int64)
        moving = np.flatnonzero(a != STOP)
        if moving.size == 0:
            return None, "움직인 기록이 없어 저장하지 않았습니다"
        # 출발 전 정지 구간은 버리되 첫 이동 직전 (STACK-1)장은 쌓기용 이력으로 남김, 도착 후 정지 구간은 버림
        start, end = max(0, int(moving[0]) - (STACK - 1)), int(moving[-1]) + 1
        f = np.stack(frames[start:end]).astype(np.uint8)
        a = a[start:end]
        t = np.asarray(times[start:end], dtype=np.float64)
        t -= t[0]
        idx = self.next_index
        path = os.path.join(DATA_DIR, f"lap_{idx:03d}.npz")
        tmp = os.path.join(DATA_DIR, f".tmp_lap_{idx:03d}.npz")
        np.savez_compressed(tmp, frames=f, actions=a, timestamps=t, config=np.array(json.dumps(self.config)))
        os.replace(tmp, path)                        # 다 쓴 뒤 이름 변경 → 깨진 파일이 남지 않음
        n_move = int((a != STOP).sum())
        self.next_index += 1
        self.saved_laps += 1
        self.saved_moving += n_move
        return path, (f"저장: {path} — {len(a)}개 (이동 {n_move}개, {t[-1]:.1f}초) / "
                      f"누적 이동 {self.saved_moving}개")


# ---------------------------------------------------------------- 화면 표시
class Display:
    """맨 아래 한 줄은 상태 표시, 그 위로 로그가 쌓임"""

    def __init__(self):
        self.status = ""

    def _write(self, s):
        sys.stdout.write(s)
        sys.stdout.flush()

    def log(self, msg):
        self._write("\r\x1b[K" + time.strftime("%H:%M:%S ") + msg + "\n" + self.status)

    def set_status(self, status):
        if status != self.status:
            self.status = status
            self._write("\r\x1b[K" + status)


class Terminated(Exception):
    """SIGTERM / SIGHUP 수신"""


def _on_terminate(signum, frame):
    raise Terminated(signal.Signals(signum).name)


# ---------------------------------------------------------------- 메인
def main():
    signal.signal(signal.SIGTERM, _on_terminate)    # 강제 종료 신호
    signal.signal(signal.SIGHUP, _on_terminate)     # SSH 연결이 끊겨 터미널이 사라질 때
    signal.signal(signal.SIGQUIT, _on_terminate)    # Ctrl+\ (기본 동작은 정리 없이 즉시 종료)
    signal.signal(signal.SIGTSTP, signal.SIG_IGN)   # Ctrl+Z 무시 (일시정지되면 워치독도 멈춰 바퀴가 계속 돎)

    robot = Robot()
    camera = None
    rec = Recorder()
    keys = KeyState()
    disp = Display()
    estop = False
    overruns = 0
    camera_was_ok = True
    exit_reason = "Q"

    try:
        robot.set_camera(CAMERA_PAN, CAMERA_TILT)
        camera = Camera()
        with Terminal() as term:
            print("W/↑ 전진 · A/← 좌회전 · D/→ 우회전 (누르는 동안만) | R 녹화 · E 저장 · X 버리기 | "
                  "Space/ESC 비상정지 · Enter 해제 | Q 종료 · Ctrl+C 즉시 종료")
            disp.log(f"준비 완료 — 저장된 바퀴 {rec.saved_laps}개, 누적 이동 샘플 {rec.saved_moving}개")
            last_status_t = 0.0
            quit_requested = False
            next_t = now()

            while not quit_requested:
                t = now()

                # 1. get_observation: 가장 최근 카메라 프레임
                frame, t_frame = camera.latest()
                camera_ok = frame is not None and (t - t_frame) < CAMERA_STALE_S
                if camera_ok != camera_was_ok:
                    camera_was_ok = camera_ok
                    disp.log("카메라 정상" if camera_ok else "카메라 프레임 없음 → 정지")

                # 2. build_state: 32×32 RGB
                state = preprocess(frame) if camera_ok else None

                # 3. receive_action_from_the_expert: 지난 대기 시간 동안 들어온 키로 정한 행동 (+ 워치독)
                had_keys = bool(keys.held)
                action, no_repeat = keys.current_action(t)
                if had_keys and not keys.held and no_repeat:
                    disp.log("키 자동 반복이 오지 않아 정지 — OS 키 반복 설정 또는 FIRST_REPEAT_GRACE_S 확인")
                if estop:
                    keys.release_all()
                if estop or not camera_ok:
                    action = STOP

                # 4. do_action: 바퀴 구동
                robot.set_wheels(*wheel_speeds(action))

                # 기록: (상태, 행동) 한 쌍
                if rec.recording and camera_ok:
                    rec.add(state, action, t)

                # 상태 표시 (0.2초마다)
                if t - last_status_t > 0.2:
                    last_status_t = t
                    mode = "■ 비상정지(Enter 해제)" if estop else ("● 녹화 중(E 저장/X 버리기)" if rec.recording
                                                                 else "대기(R 녹화 시작)")
                    total = rec.saved_moving
                    disp.set_status(f"[{mode}] 행동:{ACTION_NAMES[action]} | 이번 바퀴 {rec.unsaved}"
                                    f"(이동 {rec.lap_moving}) | 저장 {rec.saved_laps}바퀴 | 누적 {total}/"
                                    f"{TARGET_SAMPLES} ({min(100, total * 100 // max(1, TARGET_SAMPLES))}%)"
                                    f" | 지연 {overruns}")

                # 5. time_sleep: 다음 주기까지 남은 시간 동안 키 입력을 받으며 대기
                next_t += PERIOD
                while True:
                    remaining = next_t - now()
                    if remaining <= 0:
                        break
                    for key, tk in term.read_keys(remaining):
                        if key in MOVE_KEYS:
                            if not estop:
                                keys.press(key, tk)
                        elif key in ("space", "esc"):
                            estop = True
                            rec.recording = False
                            keys.release_all()
                            robot.stop()                       # 다음 주기를 기다리지 않고 즉시 정지
                            disp.log("비상정지 → 정지.  Enter: 해제 / E: 이번 바퀴 저장 / X: 버리기")
                        elif key == "enter":
                            if estop:
                                estop = False
                                keys.release_all()
                                disp.log("비상정지 해제")
                        elif key == "r":
                            if rec.recording:
                                disp.log("이미 녹화 중입니다")
                            elif rec.unsaved:
                                disp.log("저장되지 않은 바퀴가 있습니다 — E(저장) 또는 X(버리기)를 먼저 누르세요")
                            else:
                                rec.start(now())
                                estop = False
                                disp.log(f"lap_{rec.next_index:03d} 녹화 시작 — 출발하세요")
                        elif key == "e":
                            keys.release_all()
                            path, msg = rec.save()
                            disp.log(msg)
                        elif key == "x":
                            keys.release_all()
                            n = rec.discard()
                            disp.log(f"이번 바퀴를 버렸습니다 ({n}개)" if n else "버릴 데이터가 없습니다")
                        elif key == "q":
                            if rec.unsaved:
                                disp.log("저장되지 않은 바퀴가 있습니다 — E(저장) 또는 X(버리기) 후 Q")
                            else:
                                quit_requested = True
                if now() - next_t > PERIOD:                    # 한 주기 넘게 늦어짐 → 기준 재설정
                    overruns += 1
                    next_t = now()

    except KeyboardInterrupt:
        exit_reason = "Ctrl+C"
    except EOFError:
        exit_reason = "입력 종료(터미널 닫힘)"
    except Terminated as e:
        exit_reason = str(e)
    finally:
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
            signal.signal(s, signal.SIG_IGN)                   # 정리하는 동안 다른 신호로 끊기지 않게
        robot.stop()                                           # 어떤 이유로 끝나든 가장 먼저 정지
        if camera is not None:
            camera.close()
        robot.stop()
        try:
            sys.stdout.write("\r\x1b[K\n")
            if rec.unsaved:
                print(f"저장되지 않은 샘플 {rec.unsaved}개는 버려졌습니다.")
            print(f"종료 ({exit_reason}): 모터 정지, 카메라 해제. "
                  f"저장된 바퀴 {rec.saved_laps}개, 누적 이동 샘플 {rec.saved_moving}개")
        except Exception:
            pass                                               # 터미널이 이미 사라진 경우


if __name__ == "__main__":
    main()
