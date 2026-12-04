#!/usr/bin/env python3
# coding: utf-8
"""
W10 자율주행: 학습한 정책(ONNX)만으로 Raspbot V2 를 주행 (강의자료 16쪽 Deployment)

    Camera Thread (30fps) : 최신 프레임만 보관
    Main Loop (수집 때와 같은 Hz):
        1. get_observation()        최신 프레임
        2. build_state()            32x32 RGB 5장 쌓기 -> (15, 32, 32)
        3. inference_action()       onnxruntime 추론 -> 행동
        4. do_action()              수집 때와 같은 바퀴 속도로 구동
        5. time_sleep()             주기 유지

모델과 같은 이름의 .json (학습 노트북이 저장)에서 주기·카메라 각도·바퀴 속도를 읽어
수집 때와 똑같은 조건으로 주행합니다. (예: w10_policy_hz7_ep10.onnx -> w10_policy_hz7_ep10.json)

사용법 (로봇 SSH 터미널, 저장소 루트에서)
    sh /home/pi/project_demo/raspbot/killprocess.sh          # Yahboom 자동실행 끄기
    python3 drive/drive_policy.py                                    # model/ 안의 모델 목록 보기
    python3 drive/drive_policy.py model/w10_policy_hz7_ep10.onnx --no-move   # 1단계: 바퀴 안 돌리고 판단만 보기
    python3 drive/drive_policy.py model/w10_policy_hz7_ep10.onnx             # 2단계: 실제 주행

키 (터미널에서)
    Enter      : 주행 시작 (처음 한 번)
    b / B      : 충돌 → 즉시 정지 후 종료, 기록을 '충돌'로 표시해 저장 (--log 없어도 저장)
    아무 키     : 즉시 정지 후 종료 (Space, q, Esc 등)
    Ctrl+C     : 즉시 정지 후 종료

모터가 즉시 멈추는 경우
    - 키 입력 / Ctrl+C / 프로그램 오류 / SIGTERM / SSH 끊김(SIGHUP)  -> finally 에서 정지
    - 카메라 프레임이 0.5초 넘게 안 들어옴                             -> 정지 후 종료
    - --max-sec 시간 초과 (기본 60초)                                   -> 정지 후 종료
    - 이 프로그램이 강제로 죽음 (kill -9, 크래시) 또는 반복문이 멈춤     -> 별도 워치독 프로세스가 정지
      (워치독은 파이프로 하트비트를 받다가, 끊기거나 0.5초 동안 안 오면 모터를 멈춤)

옵션
    --no-move       모터를 돌리지 않고 판단(행동·확률)만 출력. 처음엔 이걸로 바퀴를 든 채 확인 권장
    --max-sec 60    최대 주행 시간 [s]
    --speed 1.0     바퀴 속도 배율 (수집 때와 다르게 하면 학습 조건과 달라지므로 처음엔 1.0 유지)
    --log           주행 기록(프레임·행동·확률)을 runs/ 에 저장 (나중에 분석용)
                    파일에 end_reason(crash/key/max_time/camera_lost/interrupt/error)·crash 가 함께 저장됨
                    충돌(b)로 끝난 기록은 파일 이름 끝에 _crash 가 붙음
    --dry-run       로봇 없이 실행 (PC 테스트용, 모터·서보 없음)
    --fake-camera   카메라 대신 랜덤 이미지 (PC 테스트용)
"""
import argparse
import glob
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np
import onnxruntime as ort

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
RUN_DIR = os.path.join(PROJECT_ROOT, "runs")

FWD, RIGHT, LEFT, STOP = 0, 1, 2, 3
NAMES = ["전진", "우회전", "좌회전", "정지"]

# 수집 노트북(raspbot_data_collection)과 같은 카메라 설정
CAM_W, CAM_H, CAM_FPS = 320, 240, 30
CAMERA_STALE_S = 0.5
WATCHDOG_TIMEOUT_S = 0.5

WATCHDOG_CODE = r"""
import os, select, sys
from Raspbot_Lib import Raspbot
bot = Raspbot()
def stop():
    for _ in range(2):
        for i in range(4):
            try: bot.Ctrl_Muto(i, 0)
            except Exception: pass
fd, timeout, stopped = sys.stdin.fileno(), float(sys.argv[1]), True
while True:
    r, _, _ = select.select([fd], [], [], timeout)
    if not r:                       # 하트비트 끊김 (메인이 멈춤)
        if not stopped:
            stop(); stopped = True
        continue
    data = os.read(fd, 64)
    if not data:                    # 파이프 닫힘 = 메인 프로세스 종료 (kill -9 포함)
        stop(); break
    stopped = False
"""


# ===================== 전처리 (수집 노트북 preprocess 와 동일) =====================
def preprocess(frame_bgr):
    """(H, W, 3) BGR -> (3, 32, 32) RGB uint8"""
    img = cv2.resize(frame_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


# ===================== 로봇 =====================
class FakeBot:
    def Ctrl_Muto(self, i, s): pass
    def Ctrl_Servo(self, i, a): pass


class Robot:
    def __init__(self, dry_run, move):
        if dry_run:
            self.bot = FakeBot()
        else:
            from Raspbot_Lib import Raspbot
            self.bot = Raspbot()
        self.move = move
        self.lock = threading.Lock()
        self.stop()

    def set_wheels(self, left, right):
        left, right = int(max(-255, min(255, left))), int(max(-255, min(255, right)))
        if not self.move:
            left = right = 0
        with self.lock:
            self.bot.Ctrl_Muto(0, left)
            self.bot.Ctrl_Muto(1, left)
            self.bot.Ctrl_Muto(2, right)
            self.bot.Ctrl_Muto(3, right)

    def stop(self):
        for _ in range(2):
            try:
                with self.lock:
                    for i in range(4):
                        self.bot.Ctrl_Muto(i, 0)
            except Exception as e:
                print("모터 정지 명령 실패:", e)

    def set_camera(self, pan, tilt):
        with self.lock:
            self.bot.Ctrl_Servo(1, int(max(0, min(180, pan))))
            self.bot.Ctrl_Servo(2, int(max(0, min(110, tilt))))


# ===================== 카메라 스레드 =====================
class Camera(threading.Thread):
    def __init__(self, fake=False):
        super().__init__(daemon=True)
        self.fake, self.lock, self.frame, self.t, self.running = fake, threading.Lock(), None, 0.0, True
        if not fake:
            self.cap = cv2.VideoCapture(0)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
            self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self.cap.isOpened():
                raise RuntimeError("카메라를 열 수 없습니다 (다른 노트북·프로그램이 쓰고 있지 않은지 확인)")

    def run(self):
        while self.running:
            if self.fake:
                ok, f = True, np.random.randint(0, 256, (CAM_H, CAM_W, 3), np.uint8)
                time.sleep(1 / 30)
            else:
                ok, f = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.t = f, time.monotonic()
            else:
                time.sleep(0.01)

    def latest(self):
        with self.lock:
            return self.frame, self.t

    def close(self):
        self.running = False
        self.join(timeout=1.0)
        if not self.fake:
            self.cap.release()


# ===================== 터미널 키 입력 =====================
class Keys:
    """터미널 raw 모드로 키를 한 글자씩 읽음. 터미널이 아니면(예: Windows 테스트) 키 기능 없이 동작"""

    def __init__(self):
        self.ok = False
        try:
            import termios, tty
            if sys.stdin.isatty():
                self.fd = sys.stdin.fileno()
                self.old = termios.tcgetattr(self.fd)
                tty.setcbreak(self.fd)
                self.termios = termios
                self.ok = True
        except Exception:
            pass

    def pressed(self, timeout=0.0):
        if not self.ok:
            return None
        r, _, _ = select.select([self.fd], [], [], max(0.0, timeout))
        return os.read(self.fd, 16) if r else None

    def flush(self):
        # 아직 안 읽은 입력을 버림 (Enter 가 \r\n 두 글자로 들어오면 남은 \n 이 '정지'로 읽히는 문제 방지)
        if self.ok:
            self.termios.tcflush(self.fd, self.termios.TCIFLUSH)

    def restore(self):
        if self.ok:
            self.termios.tcsetattr(self.fd, self.termios.TCSADRAIN, self.old)


def _raise_exit(signum, frame):
    raise SystemExit(f"signal {signum}")


def list_models():
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "model", "*.onnx")) + glob.glob("*.onnx"))
    print("사용할 모델을 지정하세요. 예: python3 drive/drive_policy.py model/w10_policy_hz7_ep10.onnx --no-move\n")
    for p in files:
        cfg = os.path.splitext(p)[0] + ".json"
        if os.path.exists(cfg):
            c = json.load(open(cfg, encoding="utf-8"))
            print(f"  {p:<36} {c.get('control_hz')}Hz  best epoch {c.get('best_epoch')}  "
                  f"val 균형정확도 {c.get('val_balanced_acc')}%  학습 샘플 {c.get('train_samples')}")
        else:
            print(f"  {p:<36} (설정 .json 없음 — 사용 불가)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--no-move", action="store_true")
    ap.add_argument("--max-sec", type=float, default=60.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake-camera", action="store_true")
    ap.add_argument("--no-watchdog", action="store_true")
    args = ap.parse_args()
    if args.model and not os.path.exists(args.model):
        args.model = os.path.join(PROJECT_ROOT, args.model)

    if not args.model:
        list_models()
        return
    cfg_path = os.path.splitext(args.model)[0] + ".json"
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    cc = cfg.get("collect_config", {})
    hz = cfg.get("control_hz") or cc.get("control_hz") or 10
    stack = cfg.get("stack", 5)
    pan, tilt = cc.get("camera_pan", 90), cc.get("camera_tilt", 20)
    sf, so, si = (cc.get("speed_forward", 60) * args.speed, cc.get("turn_outer", 60) * args.speed,
                  cc.get("turn_inner", 0) * args.speed)
    drop_stop = cfg.get("train_preprocess", {}).get("DROP_STOP", False)
    wheel = {FWD: (sf, sf), RIGHT: (so, si), LEFT: (si, so), STOP: (0, 0)}

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    allowed = [a for a in (FWD, RIGHT, LEFT, STOP) if not (drop_stop and a == STOP)]

    print(f"모델 {args.model}  ({hz}Hz, {stack}장, val 균형정확도 {cfg.get('val_balanced_acc')}%)")
    print(f"카메라 pan {pan} / tilt {tilt},  바퀴: 전진 {sf:.0f}, 회전 바깥 {so:.0f} / 안쪽 {si:.0f}"
          + ("  (정지는 학습 안 됨 → 선택지에서 제외)" if drop_stop else ""))
    if args.no_move:
        print("※ --no-move: 모터는 돌지 않고 판단만 출력합니다")

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _raise_exit)

    robot, cam, keys, wd = None, None, Keys(), None
    log = {"frames": [], "actions": [], "probs": [], "times": []}
    end_reason = "error"                                # 정상 경로에서 덮어씀. 예외로 끝나면 error 로 남음
    period = 1.0 / hz
    try:
        robot = Robot(args.dry_run, move=not args.no_move)
        robot.set_camera(pan, tilt)
        cam = Camera(fake=args.fake_camera)
        cam.start()
        t_end = time.monotonic() + 3.0
        while cam.latest()[0] is None and time.monotonic() < t_end:
            time.sleep(0.05)
        if cam.latest()[0] is None:
            raise RuntimeError("카메라 영상이 들어오지 않습니다")

        if not args.dry_run and not args.no_watchdog:
            wd = subprocess.Popen([sys.executable, "-c", WATCHDOG_CODE, str(WATCHDOG_TIMEOUT_S)],
                                  stdin=subprocess.PIPE, start_new_session=True, cwd=PROJECT_ROOT)

        # 출발 전: 서 있는 상태로 (stack-1)장 이력을 채움 (수집 때 출발 직전 4장을 남긴 것과 같은 조건)
        frames = deque(maxlen=stack)
        if keys.ok:
            print("\n로봇을 출발점에 놓고 Enter 를 누르면 출발합니다 (아무 키나 누르면 정지·종료)")
            while True:
                k = keys.pressed(0.1)
                if wd:
                    wd.stdin.write(b"."); wd.stdin.flush()
                if k and k in (b"\n", b"\r"):
                    break
                if k:
                    print("시작 전 종료")
                    return
        for _ in range(stack - 1):
            frames.append(preprocess(cam.latest()[0]))
            time.sleep(period)

        keys.flush()
        print("출발!  (b: 충돌로 기록하고 정지 / 아무 키: 정지)")
        t0 = time.monotonic()
        next_t = time.perf_counter()
        overrun, counts = 0, [0, 0, 0, 0]
        while True:
            now = time.monotonic()
            if now - t0 > args.max_sec:
                print(f"\n최대 시간 {args.max_sec:.0f}초 → 정지")
                end_reason = "max_time"
                break
            k = keys.pressed(0.0)
            if k and not (now - t0 < 1.0 and k.strip(b"\r\n") == b""):   # 출발 직후 1초 안의 줄바꿈 잔여는 무시
                if b"b" in k.lower():
                    robot.stop()                       # 충돌: 기록 저장보다 정지를 먼저
                    print("\n충돌(b) → 정지, 기록에 충돌로 표시")
                    end_reason = "crash"
                else:
                    print("\n키 입력 → 정지")
                    end_reason = "key"
                break

            # 1. get_observation
            frame, t_frame = cam.latest()
            if frame is None or now - t_frame > CAMERA_STALE_S:
                print("\n카메라 프레임이 끊김 → 정지")
                end_reason = "camera_lost"
                break
            # 2. build_state
            small = preprocess(frame)
            frames.append(small)
            x = np.stack(frames).astype(np.float32).reshape(1, stack * 3, 32, 32) / 255.0
            # 3. inference
            logits = sess.run(None, {in_name: x})[0][0]
            p = np.exp(logits - logits.max()); p /= p.sum()
            action = max(allowed, key=lambda a: logits[a])
            # 4. do_action
            robot.set_wheels(*wheel[action])
            counts[action] += 1
            if wd:
                wd.stdin.write(b"."); wd.stdin.flush()
            # 충돌 시에는 --log 가 없어도 저장하므로 항상 쌓아 둠 (32x32 라 60초에 약 1MB)
            log["frames"].append(small); log["actions"].append(action)
            log["probs"].append(p); log["times"].append(now - t0)
            print(f"\r{now - t0:6.1f}s  {NAMES[action]:<4}  "
                  f"전진 {p[FWD]:.2f}  우 {p[RIGHT]:.2f}  좌 {p[LEFT]:.2f}  정지 {p[STOP]:.2f}  "
                  f"| 주기 초과 {overrun}", end="", flush=True)

            # 5. time_sleep
            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                overrun += 1
                next_t = time.perf_counter()
        print(f"\n행동 횟수: 전진 {counts[FWD]}, 우회전 {counts[RIGHT]}, 좌회전 {counts[LEFT]}, 정지 {counts[STOP]}")

    except (KeyboardInterrupt, SystemExit) as e:
        print(f"\n중단 ({type(e).__name__}) → 정지")
        end_reason = "interrupt"
    finally:
        if robot is not None:
            robot.stop()                               # 어떤 경로로 끝나든 가장 먼저 정지
        if wd is not None:
            try:
                wd.stdin.close()                       # 워치독도 정지 명령을 한 번 더 보내고 종료
                wd.wait(timeout=1.0)
            except Exception:
                pass
        if cam is not None:
            cam.close()
        keys.restore()
        crash = end_reason == "crash"
        if (args.log or crash) and log["actions"]:
            os.makedirs(RUN_DIR, exist_ok=True)
            path = os.path.join(RUN_DIR, time.strftime("drive_%Y%m%d_%H%M%S")
                                + ("_crash" if crash else "") + ".npz")
            np.savez_compressed(path, frames=np.array(log["frames"], np.uint8),
                                actions=np.array(log["actions"], np.int64), probs=np.array(log["probs"]),
                                times=np.array(log["times"]), model=np.array(args.model),
                                end_reason=np.array(end_reason), crash=np.array(crash),
                                end_time=np.array(log["times"][-1]))
            print("주행 기록 저장:", path, f"(종료 이유: {end_reason})")
        print("종료: 모터 정지")


if __name__ == "__main__":
    main()
