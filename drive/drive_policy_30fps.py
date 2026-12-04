#!/usr/bin/env python3
# coding: utf-8
"""
W10 자율주행 — 카메라 30fps(MJPG) 버전.  drive_policy.py 와 주행 로직·키·안전장치는 같고 카메라 설정만 다름

    drive_policy.py       : 320x240 YUYV 요청 → 카메라가 640x480 YUYV 로 맞춤 (최대 15fps, 어두우면 자동노출이 7.5fps 로 낮춤)
    drive_policy_30fps.py : 640x480 MJPG 30fps 요청 (이 카메라는 640x480 미만을 지원하지 않으므로 해상도는 기존과 같음)
                            → 프레임 간격 133ms → 33ms, 판단에 쓰는 화면이 더 최신이 됨
                            ※ 어두우면 자동노출 때문에 30fps 보다 낮게 나올 수 있음 (실제 Hz 는 화면·로그로 확인)
                            ※ 노출·밝기 등 카메라 컨트롤은 건드리지 않음 (끝난 뒤 다른 프로그램에 남는 설정 없음)

    Camera Thread : grab(프레임 받기) → retrieve(MJPG 디코딩) → 최신 프레임만 보관
    Main Loop (모델 .json 의 Hz, 보통 7Hz):
        1. get_observation()   최신 프레임
        2. build_state()       32x32 RGB stack장 쌓기 -> (stack*3, 32, 32)
        3. inference_action()  onnxruntime 추론 -> 행동
        4. do_action()         수집 때와 같은 바퀴 속도로 구동
        5. time_sleep()        주기 유지

사용법 (로봇 SSH 터미널에서)
    sh /home/pi/project_demo/raspbot/killprocess.sh
    python3 drive/drive_policy_30fps.py                                         # 모델 목록
    python3 drive/drive_policy_30fps.py model/w10_policy_hz7_stopgo_ep40.onnx --no-move --log   # 판단·타이밍만 확인
    python3 drive/drive_policy_30fps.py model/w10_policy_hz7_stopgo_ep40.onnx --log             # 실제 주행
    python3 drive/drive_policy_30fps.py model/policy_stack10.onnx --stack 10 --no-move --log   # 10장 모델 확인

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

옵션
    --no-move       모터를 돌리지 않고 판단(행동·확률)만 출력
    --max-sec 60    최대 주행 시간 [s]
    --speed 1.0     바퀴 속도 배율 (처음엔 1.0 유지)
    --stack 10      입력 프레임 수 (생략 시 JSON의 stack, 없으면 ONNX 채널 수에서 계산)
    --log           주행 기록을 runs/drive_날짜_시각_30fps.npz 로 저장 (충돌이면 ..._30fps_crash.npz)
                    저장 항목
                      frames/actions/probs/times      스텝별 32x32 화면·행동·확률·출발 후 시각
                      model/hz/end_reason/crash/end_time
                      stack                           모델 입력 프레임 수
                      loop_dt     제어 루프 실행 간격 [s]
                      cmd_age     루프 시작 시점의 마지막 명령의 나이 [s]
                      frame_age   관측 시점에 쓴 프레임의 나이 [s]
                      obs_to_cmd  프레임 도착 ~ 모터 명령 완료 [s]
                      infer_ms    추론 시간 [ms]
                      wheel_ms    모터 명령(I2C) 시간 [ms]
                      cam_new     직전 스텝 이후 새로 들어온 프레임 수
                      cmd_times   모터 명령 완료 시각 [s]
                      step_decode_ms  그 스텝에 쓴 프레임의 MJPG 디코딩 시간 [ms]
                      cam_times       주행 구간에 들어온 모든 카메라 프레임의 도착 시각 [s] (실제 Hz 계산용)
                      cam_grab_ms     프레임마다 grab 이 기다린 시간 [ms] (다음 프레임이 나올 때까지)
                      cam_decode_ms   프레임마다 디코딩(retrieve) 시간 [ms]
                      cam_mode        실제 카메라 모드 (해상도·형식·설정 fps, JSON 문자열)
                    주행이 끝나면 (--log 없어도) 타이밍 요약을 화면에 출력
    --show 파일     저장된 기록의 행동·타이밍 요약만 출력 (drive_policy.py 로 만든 기록도 읽음)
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

# 카메라: 640x480 MJPG 30fps (이 카메라에서 30fps 가 되는 가장 작은 모드)
CAM_W, CAM_H, CAM_FPS, CAM_FOURCC = 1280, 720, 30, "MJPG"
CAMERA_STALE_S = 0.5
WATCHDOG_TIMEOUT_S = 0.5
LOG_SUFFIX = "_30fps"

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


# ===================== 카메라 스레드 (MJPG 30fps) =====================
def _fourcc_str(v):
    v = int(v)
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))


class Camera(threading.Thread):
    def __init__(self, fake=False, buffers=4):
        super().__init__(daemon=True)
        self.fake, self.lock, self.frame, self.t, self.running = fake, threading.Lock(), None, 0.0, True
        self.count = 0                                  # 지금까지 들어온 프레임 수 (프레임 번호)
        self.dec_ms = 0.0                               # 최신 프레임의 디코딩 시간
        self.arrivals = deque(maxlen=12000)             # (도착 시각, grab 대기 ms, 디코딩 ms)
        if fake:
            self.mode = {"width": CAM_W, "height": CAM_H, "fourcc": "FAKE", "fps_set": CAM_FPS}
            return
        self.cap = cv2.VideoCapture(0,cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise RuntimeError("카메라를 열 수 없습니다 (다른 노트북·프로그램이 쓰고 있지 않은지 확인)")
        # 형식(FOURCC)을 먼저 정해야 해상도·fps 가 그 형식 기준으로 잡힘
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAM_FOURCC))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        if buffers > 0:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, buffers)
        print(f"카메라 버퍼: 요청 {buffers} (0=기본값 유지), 적용 {self.cap.get(cv2.CAP_PROP_BUFFERSIZE):g}")
        self.mode = {"width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     "fourcc": _fourcc_str(self.cap.get(cv2.CAP_PROP_FOURCC)),
                     "fps_set": float(self.cap.get(cv2.CAP_PROP_FPS))}
        if (self.mode["width"] != CAM_W or self.mode["height"] != CAM_H
                or self.mode["fourcc"] != CAM_FOURCC or self.mode["fps_set"] < CAM_FPS - 0.5):
            print(f"[경고] 카메라가 요청한 모드({CAM_W}x{CAM_H} {CAM_FOURCC} {CAM_FPS}fps)로 열리지 않았습니다: {self.mode}")

    def run(self):
        while self.running:
            if self.fake:
                t_g = time.perf_counter()
                time.sleep(1 / CAM_FPS)
                grab_ms = (time.perf_counter() - t_g) * 1000
                t_d = time.perf_counter()
                ok, f = True, np.random.randint(0, 256, (CAM_H, CAM_W, 3), np.uint8)
                dec_ms = (time.perf_counter() - t_d) * 1000
            else:
                t_g = time.perf_counter()
                ok = self.cap.grab()                    # 다음 프레임이 나올 때까지 기다림 (압축된 채로)
                grab_ms = (time.perf_counter() - t_g) * 1000
                t_d = time.perf_counter()
                if ok:
                    ok, f = self.cap.retrieve()         # MJPG 디코딩 → BGR
                dec_ms = (time.perf_counter() - t_d) * 1000
            if ok:
                t = time.monotonic()
                with self.lock:
                    self.frame, self.t, self.dec_ms = f, t, dec_ms
                    self.count += 1
                    self.arrivals.append((t, grab_ms, dec_ms))
            else:
                time.sleep(0.01)

    def latest(self):
        with self.lock:
            return self.frame, self.t

    def snapshot(self):
        # (프레임, 도착 시각, 프레임 번호, 그 프레임 디코딩 ms)
        with self.lock:
            return self.frame, self.t, self.count, self.dec_ms

    def recent_hz(self, window=1.0):
        with self.lock:
            ts = [a[0] for a in self.arrivals]
        if len(ts) < 2:
            return 0.0
        recent = [t for t in ts if t >= ts[-1] - window]
        return (len(recent) - 1) / max(recent[-1] - recent[0], 1e-6) if len(recent) > 1 else 0.0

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


# ===================== 타이밍 기록·요약 =====================
TIMING_KEYS = ["loop_dt", "cmd_age", "frame_age", "obs_to_cmd", "infer_ms", "wheel_ms", "cam_new", "cmd_times",
               "step_decode_ms"]


def print_timing(d, hz):
    """주행 기록(dict 또는 npz)의 타이밍 요약. 시간 값은 초 단위로 저장, ms 로 출력"""
    if "loop_dt" not in d:
        print("이 기록에는 타이밍 정보가 없습니다 (타이밍 기록 추가 전 버전으로 주행한 기록)")
        return
    target = 1000.0 / hz

    def row(name, v, scale=1000.0, note=""):
        v = np.asarray(v, float) * scale
        v = v[np.isfinite(v)]
        if len(v) == 0:
            print(f"  {name:<22} -")
            return
        print(f"  {name:<22} 평균 {v.mean():6.1f}  중앙 {np.median(v):6.1f}  p95 {np.percentile(v, 95):6.1f}"
              f"  최대 {v.max():6.1f} ms{note}")

    mode = d.get("cam_mode")
    if mode is not None:
        m = json.loads(str(mode))
        print(f"\n[카메라 모드]  {m.get('width')}x{m.get('height')} {m.get('fourcc')} 설정 {m.get('fps_set'):.0f}fps")
    print(f"\n[타이밍]  목표 주기 {target:.0f} ms ({hz}Hz)")
    ld = np.asarray(d["loop_dt"], float)
    over = int(np.sum(ld[np.isfinite(ld)] > 1.2 / hz))
    row("제어 루프 실행 간격", ld, note=f"   (목표의 1.2배 초과 {over}회)")
    row("명령 간격", np.diff(np.asarray(d["cmd_times"], float)))
    row("마지막 명령의 나이", d["cmd_age"], note="   (루프 시작 시점에 직전 모터 명령이 얼마나 오래됐나)")
    row("프레임 나이", d["frame_age"], note="   (관측 시점에 쓴 카메라 프레임이 얼마나 오래됐나)")
    row("관측→명령 지연", d["obs_to_cmd"], note="   (프레임 도착 ~ 모터 명령 완료)")
    row("추론 시간", d["infer_ms"], scale=1.0)
    row("모터 명령 시간", d["wheel_ms"], scale=1.0, note="   (I2C 바퀴 4개)")
    if "step_decode_ms" in d:
        row("디코딩 (스텝에 쓴 프레임)", d["step_decode_ms"], scale=1.0, note="   (MJPG → BGR)")
    cn = np.asarray(d["cam_new"], int)[1:]              # 첫 스텝은 기준이 없어 제외
    if len(cn):
        print(f"  같은 프레임 재사용        {int(np.sum(cn == 0))}회 / {len(cn)}스텝"
              f"   (루프 사이에 새 프레임이 안 들어옴)  스텝당 새 프레임 평균 {cn.mean():.1f}장")
    ct = np.asarray(d.get("cam_times", []), float)
    if len(ct) > 1:
        gaps = np.diff(ct) * 1000
        print(f"  카메라 실제 출력          {(len(ct) - 1) / (ct[-1] - ct[0]):5.1f} Hz"
              f"   (프레임 간격 평균 {gaps.mean():.1f} / p95 {np.percentile(gaps, 95):.1f} / 최대 {gaps.max():.1f} ms)")
    if "cam_decode_ms" in d and len(d["cam_decode_ms"]):
        row("디코딩 (모든 프레임)", d["cam_decode_ms"], scale=1.0)
        row("grab 대기 (모든 프레임)", d["cam_grab_ms"], scale=1.0, note="   (다음 프레임이 나올 때까지)")


def show_log(path):
    with np.load(path) as rec:
        d = {k: rec[k] for k in rec.files if k != "frames"}
    a = d["actions"]
    print(f"{path}: {len(a)}스텝, {float(d['times'][-1]):.1f}s, 모델 {d.get('model')}, "
          f"종료 이유 {d.get('end_reason', '-')}")
    print("행동 횟수: " + ", ".join(f"{NAMES[i]} {int(np.sum(a == i))}" for i in range(4)))
    print_timing(d, float(d["hz"]) if "hz" in d else 7.0)


def _raise_exit(signum, frame):
    raise SystemExit(f"signal {signum}")


def list_models():
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "model", "*.onnx")) + glob.glob("*.onnx"))
    print("사용할 모델을 지정하세요. 예: python3 drive/drive_policy_30fps.py model/w10_policy_hz7_stopgo_ep40.onnx --no-move\n")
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
    ap.add_argument("--stack", type=int, help="입력 프레임 수. JSON의 stack보다 우선하며 ONNX 입력과 일치해야 함")
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake-camera", action="store_true")
    ap.add_argument("--camera-buffers", type=int, choices=(0, 1, 2, 4), default=4,
                    help="카메라 버퍼 수 비교: 0=기본값 유지, 기본 4")
    ap.add_argument("--no-watchdog", action="store_true")
    ap.add_argument("--show", metavar="RUN_NPZ", help="저장된 주행 기록의 행동·타이밍 요약만 출력 (로봇 불필요)")
    args = ap.parse_args()
    if args.model and not os.path.exists(args.model):
        args.model = os.path.join(PROJECT_ROOT, args.model)

    if args.show:
        if not os.path.exists(args.show):
            args.show = os.path.join(PROJECT_ROOT, args.show)
        show_log(args.show)
        return
    if not args.model:
        list_models()
        return
    cfg_path = os.path.splitext(args.model)[0] + ".json"
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    cc = cfg.get("collect_config", {})
    hz = cfg.get("control_hz") or cc.get("control_hz") or 10
    pan, tilt = cc.get("camera_pan", 90), cc.get("camera_tilt", 20)
    sf, so, si = (cc.get("speed_forward", 60) * args.speed, cc.get("turn_outer", 60) * args.speed,
                  cc.get("turn_inner", 0) * args.speed)
    drop_stop = cfg.get("train_preprocess", {}).get("DROP_STOP", False)
    wheel = {FWD: (sf, sf), RIGHT: (so, si), LEFT: (si, so), STOP: (0, 0)}

    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    model_input = sess.get_inputs()[0]
    in_name = model_input.name
    if len(model_input.shape) != 4:
        ap.error(f"ONNX 입력은 (N, stack*3, 32, 32)여야 합니다: {model_input.shape}")
    channels = model_input.shape[1]
    stack = args.stack if args.stack is not None else cfg.get("stack")
    if stack is None:
        stack = channels // 3 if isinstance(channels, int) and channels > 0 and channels % 3 == 0 else 5
    if isinstance(stack, bool) or not isinstance(stack, int) or stack < 1:
        ap.error("stack은 1 이상의 정수여야 합니다")
    if isinstance(channels, int) and channels != stack * 3:
        ap.error(f"stack={stack}은 {stack * 3}채널이지만 ONNX 입력은 {channels}채널입니다. 모델과 stack을 맞추세요")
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
    log.update({k: [] for k in TIMING_KEYS})
    t0 = None
    end_reason = "error"                               # 정상 경로에서 덮어씀. 예외로 끝나면 error 로 남음
    period = 1.0 / hz
    try:
        robot = Robot(args.dry_run, move=not args.no_move)
        robot.set_camera(pan, tilt)
        cam = Camera(fake=args.fake_camera, buffers=args.camera_buffers)
        m = cam.mode
        print(f"카메라 모드: {m['width']}x{m['height']} {m['fourcc']} 설정 {m['fps_set']:.0f}fps "
              f"(실제 Hz 는 주행 줄의 '카메라' 값·끝난 뒤 타이밍 요약에서 확인)")
        cam.start()
        t_end = time.monotonic() + 3.0
        while cam.latest()[0] is None and time.monotonic() < t_end:
            time.sleep(0.05)
        if cam.latest()[0] is None:
            raise RuntimeError("카메라 영상이 들어오지 않습니다")

        if not args.dry_run and not args.no_watchdog:
            wd = subprocess.Popen([sys.executable, "-c", WATCHDOG_CODE, str(WATCHDOG_TIMEOUT_S)],
                                  stdin=subprocess.PIPE, start_new_session=True, cwd=PROJECT_ROOT)

        # 출발 전: 서 있는 상태로 (stack-1)장 이력을 채움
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
        prev_now, last_cmd_t, prev_fid = None, None, None
        while True:
            now = time.monotonic()
            loop_dt = now - prev_now if prev_now is not None else float("nan")       # 제어 루프 실행 간격
            cmd_age = now - last_cmd_t if last_cmd_t is not None else float("nan")   # 마지막 명령의 나이
            prev_now = now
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
            frame, t_frame, fid, dec_ms = cam.snapshot()
            if frame is None or now - t_frame > CAMERA_STALE_S:
                print("\n카메라 프레임이 끊김 → 정지")
                end_reason = "camera_lost"
                break
            frame_age = now - t_frame                                               # 프레임 나이
            cam_new = fid - prev_fid if prev_fid is not None else -1               # 직전 스텝 이후 새 프레임 수
            prev_fid = fid
            # 2. build_state
            small = preprocess(frame)
            frames.append(small)
            x = np.stack(frames).astype(np.float32).reshape(1, stack * 3, 32, 32) / 255.0
            # 3. inference
            t_i = time.perf_counter()
            logits = sess.run(None, {in_name: x})[0][0]
            infer_ms = (time.perf_counter() - t_i) * 1000
            p = np.exp(logits - logits.max()); p /= p.sum()
            action = max(allowed, key=lambda a: logits[a])
            # 4. do_action
            t_w = time.perf_counter()
            robot.set_wheels(*wheel[action])
            wheel_ms = (time.perf_counter() - t_w) * 1000
            last_cmd_t = time.monotonic()
            counts[action] += 1
            if wd:
                wd.stdin.write(b"."); wd.stdin.flush()
            # 충돌 시에는 --log 가 없어도 저장하므로 항상 쌓아 둠 (32x32 라 60초에 약 1MB)
            log["frames"].append(small); log["actions"].append(action)
            log["probs"].append(p); log["times"].append(now - t0)
            for k, v in zip(TIMING_KEYS, (loop_dt, cmd_age, frame_age, last_cmd_t - t_frame,
                                          infer_ms, wheel_ms, cam_new, last_cmd_t - t0, dec_ms)):
                log[k].append(v)
            print(f"\r{now - t0:6.1f}s  {NAMES[action]:<4}  "
                  f"전진 {p[FWD]:.2f}  우 {p[RIGHT]:.2f}  좌 {p[LEFT]:.2f}  정지 {p[STOP]:.2f}  "
                  f"| 루프 {loop_dt * 1000:4.0f}ms 추론 {infer_ms:4.1f}ms 프레임 {frame_age * 1000:3.0f}ms "
                  f"카메라 {cam.recent_hz():4.1f}Hz 디코딩 {dec_ms:4.1f}ms | 주기 초과 {overrun}  ",
                  end="", flush=True)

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
        timing = None
        if log["actions"] and t0 is not None:
            # 주행 구간(첫 스텝 1초 전 ~ 마지막 스텝)에 들어온 카메라 프레임 (출발 기준 초)
            arr = [a for a in (list(cam.arrivals) if cam is not None else [])
                   if log["times"][0] - 1.0 <= a[0] - t0 <= log["times"][-1]]
            timing = {k: np.array(log[k], np.int64 if k == "cam_new" else np.float64) for k in TIMING_KEYS}
            timing["cam_times"] = np.array([a[0] - t0 for a in arr], np.float64)
            timing["cam_grab_ms"] = np.array([a[1] for a in arr], np.float64)
            timing["cam_decode_ms"] = np.array([a[2] for a in arr], np.float64)
            timing["cam_mode"] = np.array(json.dumps(cam.mode if cam is not None else {}))
            print_timing(timing, hz)
        if (args.log or crash) and timing is not None:
            os.makedirs(RUN_DIR, exist_ok=True)
            path = os.path.join(RUN_DIR, time.strftime("drive_%Y%m%d_%H%M%S") + LOG_SUFFIX
                                + ("_crash" if crash else "") + ".npz")
            np.savez_compressed(path, frames=np.array(log["frames"], np.uint8),
                                actions=np.array(log["actions"], np.int64), probs=np.array(log["probs"]),
                                times=np.array(log["times"]), model=np.array(args.model),
                                end_reason=np.array(end_reason), crash=np.array(crash),
                                end_time=np.array(log["times"][-1]), hz=np.array(float(hz)),
                                stack=np.array(stack), **timing)
            print("주행 기록 저장:", path, f"(종료 이유: {end_reason})")
        print("종료: 모터 정지")


if __name__ == "__main__":
    main()
