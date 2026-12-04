#!/usr/bin/env python3
# coding: utf-8
"""
Raspbot V2 주행 (2026-11-30): W10 모방학습 정책 + 랩(코너) 세기 + 시작·종료 부저.
TP1 의 drive_tp1.py / tp1_policy.py 를 기반으로, 로봇에서 쓰는 기능만 남겨 파일 하나로 만든 것.
카메라(640x480 MJPG 30fps)·워치독·키·타이밍 기록은 drive_policy_30fps.py 와 같음.

  Enter       → 시작 부저 + 바로 출발 (Enter 전부터 서 있는 화면으로 5장 이력을 채워 둠)
  주행        → 매 주기: 모델 행동 + 코너 수(랩) + 종료 판단
  랩 세기     → 좌회전이 3스텝 이상 이어지면 코너 1개, 코너 4개 = 1바퀴 (반시계 트랙)
                (11-23 실주행 60초 기록에서 39코너 = 실제와 일치. 헷갈리는 짧은 코너는 덜 세는 쪽으로 합침)
  종료 부저   → 프로그램이 자동으로 울림 (사람이 누르지 않음). 울리는 순간 모터 정지
                코너 4×laps 개를 돈 뒤 전진 N스텝 (기본 N=5, TP1 시뮬로 정한 값. 실물에서 아직 확인 안 됨)
                못 울리고 코너를 하나 더 돌면 그 순간 늦은 부저 (--no-fallback 이면 부저 없이 정지)

사용법 (로봇 SSH 터미널, 이 파일과 모델 .onnx/.json 이 있는 ~/26_11_23 에서)
    sh /home/pi/project_demo/raspbot/killprocess.sh
    python3 drive/drive_policy_1130.py                                                     # 모델 목록
    python3 drive/drive_policy_1130.py model/w10_policy_hz7_stopgo_ep40.onnx --no-move --no-beep  # 바퀴·부저 없이 판단만
    python3 drive/drive_policy_1130.py model/w10_policy_hz7_stopgo_ep40.onnx --laps 1             # 1바퀴 시험
    python3 drive/drive_policy_1130.py model/w10_policy_hz7_stopgo_ep40.onnx                      # 3바퀴

키 (터미널)
    Enter      : 시작 부저 + 출발 (처음 한 번)
    b / B      : 충돌 → 즉시 정지 후 종료, 기록에 '충돌' 표시
    아무 키     : 즉시 정지 후 종료
    Ctrl+C     : 즉시 정지 후 종료

모터·부저가 즉시 멈추는 경우
    - 키 입력 / Ctrl+C / 프로그램 오류 / SIGTERM / SSH 끊김(SIGHUP)  -> finally 에서 정지 (부저도 끔)
    - 카메라 프레임이 0.5초 넘게 안 들어옴 / --max-sec 초과          -> 정지 후 종료
    - 프로그램이 강제로 죽음 (kill -9, 크래시) 또는 반복문이 멈춤     -> 별도 워치독 프로세스가 모터·부저 정지

옵션
    --laps 3            바퀴 수 (시험할 때 1)
    --end-steps N       마지막 코너 뒤 전진 몇 스텝에 종료 부저 (기본 5)
    --no-fallback       코너를 하나 더 돌았을 때의 늦은 부저 끄기 (그때는 부저 없이 정지)
    --no-beep           부저 안 울림 (조용히 시험). 판단·기록은 그대로
    --no-move           모터를 돌리지 않고 판단만 출력
    --max-sec 60        최대 주행 시간 [s]
    --speed 1.0         바퀴 속도 배율 (처음엔 1.0 유지)
    --no-log            기록 저장 안 함 (기본: 매 주행을 runs/drive1130_날짜_시각_종료이유.npz 로 저장, 충돌은 항상 저장)
    --show 기록.npz      저장된 기록의 랩·부저·타이밍 요약만 출력
    --dry-run / --fake-camera / --no-watchdog   PC 시험용 (모터·서보 없음 / 랜덤 화면 / 워치독 끔)

기록 항목 (drive_policy_30fps.py 의 항목 + 랩·부저)
    frames/actions/probs/times, model/hz/end_reason/crash/end_time, 타이밍(loop_dt, cmd_age, frame_age, obs_to_cmd,
    infer_ms, wheel_ms, cam_new, cmd_times, step_decode_ms, cam_times, cam_grab_ms, cam_decode_ms, cam_mode),
    corners(스텝별 코너 수), laps_done(스텝별 완료 바퀴 수 = 코너 // 4), fwd_after(마지막 코너 뒤 전진 스텝),
    corner_starts(각 코너의 첫 좌회전 스텝), laps, end_steps, fallback, beep,
    start_beep_time(시작 부저 시각, 0), finish_time(종료 부저 시각, 없으면 -1), finish_by(steps / fallback)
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

# 카메라: 640x480 MJPG 30fps (drive_policy_30fps.py 와 동일)
CAM_W, CAM_H, CAM_FPS, CAM_FOURCC = 640, 480, 30, "MJPG"
CAMERA_STALE_S = 0.5
WATCHDOG_TIMEOUT_S = 0.5
START_BEEP_S, END_BEEP_S = 0.3, 0.5           # 부저 길이 [s]
CORNERS_PER_LAP = 4
DEFAULT_END_STEPS = 5                          # TP1 시뮬 sweep 결과 (조기부저 0, 선 넘은 거리 하위 5% ≥ 3cm 인 최소값)

WATCHDOG_CODE = r"""
import os, select, sys
from Raspbot_Lib import Raspbot
bot = Raspbot()
def stop():
    for _ in range(2):
        for i in range(4):
            try: bot.Ctrl_Muto(i, 0)
            except Exception: pass
        try: bot.Ctrl_BEEP_Switch(0)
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


# ===================== 전처리 (수집 노트북·drive_policy 와 동일) =====================
def preprocess(frame_bgr):
    """(H, W, 3) BGR -> (3, 32, 32) RGB uint8"""
    img = cv2.resize(frame_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


# ===================== 랩(코너) 세기 (tp1_policy.CornerCounter 와 동일) =====================
class CornerCounter:
    """좌회전 min_left 스텝 이상 연속 (중간에 다른 행동 1스텝은 봐줌) = 코너 1개.
    코너가 끝났다고 보는 조건 = 좌회전 아닌 행동 min_gap 스텝 연속 (실주행 기록: 코너 사이 직진은 최소 4스텝).
    단 좌회전이 min_left 스텝뿐인 '짧은 코너'는 min_gap_short 스텝까지 기다리고, 그 안에 좌회전이 다시 나오면
    같은 코너로 합침 ← 더 세면 조기부저(실격), 덜 세면 한 코너 늦은 부저(유효)라 헷갈리면 덜 세는 쪽.
    starts[i] = i+1 번째 코너의 첫 좌회전 스텝 번호."""

    def __init__(self, min_left=3, min_gap=3, min_gap_short=5):
        self.min_left, self.min_gap, self.min_gap_short = min_left, min_gap, min_gap_short
        self.reset()

    def reset(self):
        self.count, self.turning, self.run, self.gap_used, self.nonleft = 0, False, 0, False, 0
        self.i, self.run_start, self.starts, self.corner_len = -1, -1, [], 0

    def update(self, a):
        """한 스텝 반영. 이 스텝에서 새 코너가 확정되면 True"""
        self.i += 1
        if self.turning:
            if a == LEFT:
                self.nonleft = 0
                self.corner_len += 1
            else:
                self.nonleft += 1
                need = self.min_gap_short if self.corner_len <= self.min_left else self.min_gap
                if self.nonleft >= need:
                    self.turning, self.run, self.gap_used = False, 0, False
            return False
        if a == LEFT:
            if self.run == 0:
                self.run_start = self.i
            self.run += 1
            if self.run >= self.min_left:
                self.count += 1
                self.starts.append(self.run_start)
                self.turning, self.nonleft, self.corner_len = True, 0, self.run
                return True
        elif self.run > 0 and not self.gap_used:
            self.gap_used = True                       # 한 스텝은 봐줌 (run 유지)
        else:
            self.run, self.gap_used = 0, False
        return False


# ===================== 정책: 모델 행동 + 랩 + 종료 판단 =====================
class LapPolicy:
    def __init__(self, model_path, laps=3, end_steps=DEFAULT_END_STEPS, speed=1.0, fallback=True):
        cfg = json.load(open(os.path.splitext(model_path)[0] + ".json", encoding="utf-8"))
        cc = cfg.get("collect_config", {})
        self.cfg = cfg
        self.hz = cfg.get("control_hz") or cc.get("control_hz") or 10
        self.stack = cfg.get("stack", 5)
        self.pan, self.tilt = cc.get("camera_pan", 90), cc.get("camera_tilt", 20)
        sf, so, si = (cc.get("speed_forward", 60) * speed, cc.get("turn_outer", 60) * speed,
                      cc.get("turn_inner", 0) * speed)
        self.wheel = {FWD: (sf, sf), RIGHT: (so, si), LEFT: (si, so), STOP: (0, 0)}
        drop = cfg.get("train_preprocess", {}).get("DROP_STOP", False)
        self.allowed = [a for a in (FWD, RIGHT, LEFT, STOP) if not (drop and a == STOP)]
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        self.laps, self.target = laps, CORNERS_PER_LAP * laps
        self.end_steps, self.fallback = end_steps, fallback
        self.corners = CornerCounter()
        self.reset()

    def reset(self):
        self.frames = deque(maxlen=self.stack)
        self.corners.reset()
        self.done = None                 # None / "finish" / "overrun"
        self.finish_by = None            # "steps" / "fallback"
        self.fwd_after = -1              # 마지막(4×laps 번째) 코너 뒤 전진 스텝 수 (-1 = 아직)

    def idle(self, frame_bgr):
        """출발 전 (서 있는 동안) 프레임 이력만 채움 (최근 stack-1 장만 남음)"""
        self.frames.append(preprocess(frame_bgr))

    def step(self, frame_bgr):
        """프레임 1장 → dict(action, wheels, probs, event, corners, laps_done, fwd_after)"""
        self.frames.append(preprocess(frame_bgr))
        while len(self.frames) < self.stack:              # idle() 을 안 불렀을 때 대비
            self.frames.appendleft(self.frames[0])
        x = np.stack(self.frames).astype(np.float32).reshape(1, self.stack * 3, 32, 32) / 255.0
        logits = self.sess.run(None, {self.in_name: x})[0][0]
        p = np.exp(logits - logits.max()); p /= p.sum()
        action = max(self.allowed, key=lambda a: logits[a])

        event = None
        prev = self.corners.count
        if self.corners.update(action):
            event = "corner"
            if self.corners.count > self.target:           # 부저 전에 코너를 하나 더 돔 = 이미 시작선을 지남
                if self.fallback:
                    self.done, event, self.finish_by = "finish", "finish", "fallback"   # 늦은 부저 (유효)
                else:
                    self.done, event = "overrun", "overrun"                          # 부저 없이 정지
        if self.corners.count >= self.target and not self.done:
            # 마지막 코너 뒤 전진 스텝: 코너를 도는 중의 좌회전은 처음부터, 직선의 짧은 보정 좌회전은 그냥 안 셈
            if prev < self.target or (action == LEFT and self.corners.turning):
                self.fwd_after = 0
            elif action == FWD:
                self.fwd_after += 1
            if self.fwd_after >= self.end_steps:
                self.done, event, self.finish_by = "finish", "finish", "steps"
        wheels = (0, 0) if self.done else self.wheel[action]
        return dict(action=action, wheels=wheels, probs=p, event=event, corners=self.corners.count,
                    laps_done=self.corners.count // CORNERS_PER_LAP, fwd_after=self.fwd_after)


# ===================== 로봇 =====================
class FakeBot:
    def Ctrl_Muto(self, i, s): pass
    def Ctrl_Servo(self, i, a): pass

    def Ctrl_BEEP_Switch(self, s):
        print(f"\n[FakeBot] 부저 {'ON' if s else 'OFF'}", flush=True)


class Robot:
    def __init__(self, dry_run, move, beep=True):
        if dry_run:
            self.bot = FakeBot()
        else:
            from Raspbot_Lib import Raspbot
            self.bot = Raspbot()
        self.move, self.beep_ok = move, beep
        self.lock = threading.Lock()
        self.stop()
        self.beep(False)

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

    def beep(self, on):
        if not self.beep_ok and on:
            return
        try:
            with self.lock:
                self.bot.Ctrl_BEEP_Switch(1 if on else 0)
        except Exception as e:
            print("부저 명령 실패:", e)

    def set_camera(self, pan, tilt):
        with self.lock:
            self.bot.Ctrl_Servo(1, int(max(0, min(180, pan))))
            self.bot.Ctrl_Servo(2, int(max(0, min(110, tilt))))


class Buzzer:
    """부저를 켜고 duration 뒤에 끄기 (타이머 스레드 → 제어 루프를 막지 않음)"""

    def __init__(self, robot):
        self.robot, self.timer = robot, None

    def beep(self, duration):
        self.robot.beep(True)
        self.timer = threading.Timer(duration, self.robot.beep, args=(False,))
        self.timer.daemon = True
        self.timer.start()

    def finish(self):
        if self.timer is not None:
            self.timer.join(timeout=2.0)
        self.robot.beep(False)


# ===================== 카메라 스레드 (MJPG 30fps, drive_policy_30fps.py 와 동일) =====================
def _fourcc_str(v):
    v = int(v)
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4))


class Camera(threading.Thread):
    def __init__(self, fake=False):
        super().__init__(daemon=True)
        self.fake, self.lock, self.frame, self.t, self.running = fake, threading.Lock(), None, 0.0, True
        self.count, self.dec_ms = 0, 0.0
        self.arrivals = deque(maxlen=12000)             # (도착 시각, grab 대기 ms, 디코딩 ms)
        if fake:
            self.mode = {"width": CAM_W, "height": CAM_H, "fourcc": "FAKE", "fps_set": CAM_FPS}
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("카메라를 열 수 없습니다 (다른 노트북·프로그램이 쓰고 있지 않은지 확인)")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*CAM_FOURCC))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)
        self.cap.set(cv2.CAP_PROP_FPS, CAM_FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.mode = {"width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                     "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                     "fourcc": _fourcc_str(self.cap.get(cv2.CAP_PROP_FOURCC)),
                     "fps_set": float(self.cap.get(cv2.CAP_PROP_FPS))}
        if self.mode["fourcc"] != CAM_FOURCC or self.mode["fps_set"] < CAM_FPS - 0.5:
            print(f"[경고] 카메라가 요청한 모드({CAM_W}x{CAM_H} {CAM_FOURCC} {CAM_FPS}fps)로 열리지 않았습니다: {self.mode}")

    def _grab(self):
        if self.fake:
            t_g = time.perf_counter()
            time.sleep(1 / CAM_FPS)
            grab_ms = (time.perf_counter() - t_g) * 1000
            t_d = time.perf_counter()
            f = np.random.randint(0, 256, (CAM_H, CAM_W, 3), np.uint8)
            return True, f, grab_ms, (time.perf_counter() - t_d) * 1000
        t_g = time.perf_counter()
        ok = self.cap.grab()                            # 다음 프레임이 나올 때까지 기다림 (압축된 채로)
        grab_ms = (time.perf_counter() - t_g) * 1000
        t_d = time.perf_counter()
        f = None
        if ok:
            ok, f = self.cap.retrieve()                 # MJPG 디코딩 → BGR
        return ok, f, grab_ms, (time.perf_counter() - t_d) * 1000

    def run(self):
        while self.running:
            ok, f, grab_ms, dec_ms = self._grab()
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


# ===================== 기록·요약 =====================
TIMING_KEYS = ["loop_dt", "cmd_age", "frame_age", "obs_to_cmd", "infer_ms", "wheel_ms", "cam_new", "cmd_times",
               "step_decode_ms"]
LAP_KEYS = ["corners", "laps_done", "fwd_after"]


def print_timing(d, hz):
    if "loop_dt" not in d:
        print("이 기록에는 타이밍 정보가 없습니다")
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
    row("추론+판단 시간", d["infer_ms"], scale=1.0, note="   (모델 + 코너·종료 판단)")
    row("모터 명령 시간", d["wheel_ms"], scale=1.0, note="   (I2C 바퀴 4개)")
    if "step_decode_ms" in d:
        row("디코딩 (스텝에 쓴 프레임)", d["step_decode_ms"], scale=1.0, note="   (MJPG → BGR)")
    cn = np.asarray(d["cam_new"], int)[1:]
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
    print(f"{path}: {len(a)}스텝, {float(d['times'][-1]):.1f}s, 모델 {d.get('model')}, 종료 이유 {d.get('end_reason', '-')}")
    if "corners" in d:
        ft = float(d.get("finish_time", -1))
        nc = int(d["corners"][-1]) if len(d["corners"]) else 0
        print(f"  랩: 목표 {int(d.get('laps', 0))}바퀴 | 코너 {nc}개 = {nc // CORNERS_PER_LAP}바퀴 + {nc % CORNERS_PER_LAP}코너"
              f" | 시작 부저 0.00s | 종료 부저 " + (f"{ft:.2f}s ({d.get('finish_by')})" if ft > 0 else "없음")
              + f" | N={int(d.get('end_steps', 0))}" + ("" if bool(d.get("beep", True)) else " (부저 꺼짐)"))
        cs = np.where(np.diff(np.r_[0, d["corners"]]) > 0)[0]
        print("  코너 확정 시각: " + ", ".join(f"{float(d['times'][i]):.1f}" for i in cs))
        ls = [i for i in cs if int(d["corners"][i]) % CORNERS_PER_LAP == 0]
        if ls:
            print("  바퀴 완료(4번째 코너) 시각: " + ", ".join(f"{float(d['times'][i]):.1f}" for i in ls))
    print("행동 횟수: " + ", ".join(f"{NAMES[i]} {int(np.sum(a == i))}" for i in range(4)))
    print_timing(d, float(d["hz"]) if "hz" in d else 7.0)


def _raise_exit(signum, frame):
    raise SystemExit(f"signal {signum}")


def list_models():
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "model", "*.onnx")) + glob.glob("*.onnx"))
    print("사용할 모델을 지정하세요. 예: python3 drive/drive_policy_1130.py model/w10_policy_hz7_stopgo_ep40.onnx --no-move\n")
    for p in files:
        cfg = os.path.splitext(p)[0] + ".json"
        if os.path.exists(cfg):
            c = json.load(open(cfg, encoding="utf-8"))
            print(f"  {p:<44} {c.get('control_hz')}Hz  val 균형정확도 {c.get('val_balanced_acc')}%")
        else:
            print(f"  {p:<44} (설정 .json 없음 — 사용 불가)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--laps", type=int, default=3)
    ap.add_argument("--end-steps", type=int, default=DEFAULT_END_STEPS)
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--no-beep", action="store_true")
    ap.add_argument("--no-move", action="store_true")
    ap.add_argument("--max-sec", type=float, default=60.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake-camera", action="store_true")
    ap.add_argument("--no-watchdog", action="store_true")
    ap.add_argument("--show", metavar="RUN_NPZ")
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
    pol = LapPolicy(args.model, laps=args.laps, end_steps=args.end_steps, speed=args.speed,
                    fallback=not args.no_fallback)
    hz, stack = pol.hz, pol.stack
    period = 1.0 / hz
    print(f"모델 {args.model}  ({hz}Hz, {stack}장, val 균형정확도 {pol.cfg.get('val_balanced_acc')}%)")
    print(f"카메라 pan {pol.pan} / tilt {pol.tilt},  바퀴: 전진 {pol.wheel[FWD][0]:.0f}, "
          f"회전 바깥 {pol.wheel[LEFT][1]:.0f} / 안쪽 {pol.wheel[LEFT][0]:.0f}")
    print(f"랩: {args.laps}바퀴 (코너 {pol.target}개), 종료 부저 = 코너 {pol.target}개 뒤 전진 {pol.end_steps}스텝"
          + ("" if args.no_fallback else f"  (못 울리면 {pol.target + 1}번째 코너에서 늦은 부저)")
          + ("  | 부저 꺼짐 (--no-beep)" if args.no_beep else ""))
    if args.no_move:
        print("※ --no-move: 모터는 돌지 않고 판단만 출력합니다")

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _raise_exit)

    robot, cam, keys, wd, buzzer = None, None, Keys(), None, None
    log = {"frames": [], "actions": [], "probs": [], "times": []}
    log.update({k: [] for k in TIMING_KEYS + LAP_KEYS})
    t0, finish_time = None, -1.0
    end_reason = "error"                               # 정상 경로에서 덮어씀. 예외로 끝나면 error 로 남음
    try:
        robot = Robot(args.dry_run, move=not args.no_move, beep=not args.no_beep)
        buzzer = Buzzer(robot)
        robot.set_camera(pol.pan, pol.tilt)
        cam = Camera(fake=args.fake_camera)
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

        # 출발 전: 서 있는 화면으로 이력 채움 (Enter 기다리는 동안 계속 → Enter 순간 바로 출발)
        pol.reset()
        if keys.ok:
            print("\n로봇을 시작선에 놓고 Enter 를 누르면 시작 부저와 함께 출발합니다 (다른 키 = 종료)")
            next_idle = time.monotonic()
            while True:
                k = keys.pressed(0.02)
                if wd:
                    wd.stdin.write(b"."); wd.stdin.flush()
                if time.monotonic() >= next_idle:
                    pol.idle(cam.latest()[0])
                    next_idle += period
                if k and k in (b"\n", b"\r"):
                    break
                if k:
                    print("시작 전 종료")
                    end_reason = "key"
                    return
        else:
            for _ in range(stack - 1):
                pol.idle(cam.latest()[0])
                time.sleep(period)

        keys.flush()
        buzzer.beep(START_BEEP_S)                       # 시작 부저 (Enter = 사람의 시작 지시)
        t0 = time.monotonic()
        print("출발! (시작 부저)  b: 충돌로 기록하고 정지 / 아무 키: 정지")
        next_t = time.perf_counter()
        overrun_n, counts = 0, [0, 0, 0, 0]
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

            frame, t_frame, fid, dec_ms = cam.snapshot()
            if frame is None or now - t_frame > CAMERA_STALE_S:
                print("\n카메라 프레임이 끊김 → 정지")
                end_reason = "camera_lost"
                break
            frame_age = now - t_frame
            cam_new = fid - prev_fid if prev_fid is not None else -1
            prev_fid = fid
            t_i = time.perf_counter()
            out = pol.step(frame)                      # 전처리 + 추론 + 코너·종료 판단
            infer_ms = (time.perf_counter() - t_i) * 1000
            action, p = out["action"], out["probs"]
            t_w = time.perf_counter()
            if out["event"] == "finish":
                robot.stop()                           # 종료: 먼저 정지, 바로 종료 부저
                buzzer.beep(END_BEEP_S)
                finish_time = time.monotonic() - t0
            elif out["event"] == "overrun":
                robot.stop()
            else:
                robot.set_wheels(*out["wheels"])
            wheel_ms = (time.perf_counter() - t_w) * 1000
            last_cmd_t = time.monotonic()
            counts[action] += 1
            if wd:
                wd.stdin.write(b"."); wd.stdin.flush()
            log["frames"].append(pol.frames[-1]); log["actions"].append(action)
            log["probs"].append(p); log["times"].append(now - t0)
            for kk, v in zip(TIMING_KEYS, (loop_dt, cmd_age, frame_age, last_cmd_t - t_frame,
                                           infer_ms, wheel_ms, cam_new, last_cmd_t - t0, dec_ms)):
                log[kk].append(v)
            for kk in LAP_KEYS:
                log[kk].append(int(out[kk]))
            if out["event"] == "corner":
                c = out["corners"]
                print(f"\n  코너 {c}/{pol.target}  ({now - t0:.1f}s)"
                      + (f"  → {c // CORNERS_PER_LAP}바퀴째 마지막 코너" if c % CORNERS_PER_LAP == 0 else ""))
            print(f"\r{now - t0:6.1f}s  {NAMES[action]:<4} 전진 {p[FWD]:.2f} 우 {p[RIGHT]:.2f} 좌 {p[LEFT]:.2f} "
                  f"| 바퀴 {out['laps_done']}/{args.laps} 코너 {out['corners']}/{pol.target} 전진후 {out['fwd_after']:>2} "
                  f"| 루프 {loop_dt * 1000:4.0f}ms 판단 {infer_ms:4.1f}ms 프레임 {frame_age * 1000:3.0f}ms "
                  f"카메라 {cam.recent_hz():4.1f}Hz ", end="", flush=True)
            if out["event"] == "finish":
                print(f"\n\n종료 부저! {args.laps}바퀴 {finish_time:.2f}s  (이유: {pol.finish_by})")
                end_reason = "finish"
                break
            if out["event"] == "overrun":
                print(f"\n\n부저 없이 {pol.target + 1}번째 코너 → 정지 (--no-fallback)")
                end_reason = "overrun"
                break

            next_t += period
            delay = next_t - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                overrun_n += 1
                next_t = time.perf_counter()
        print(f"\n행동 횟수: 전진 {counts[FWD]}, 우회전 {counts[RIGHT]}, 좌회전 {counts[LEFT]}, 정지 {counts[STOP]}"
              f"  | 주기 초과 {overrun_n}회")

    except (KeyboardInterrupt, SystemExit) as e:
        print(f"\n중단 ({type(e).__name__}) → 정지")
        end_reason = "interrupt"
    finally:
        if robot is not None:
            robot.stop()                               # 어떤 경로로 끝나든 가장 먼저 정지
        if buzzer is not None:
            buzzer.finish()                            # 울리던 부저는 끝까지 울리고 끔 (모터는 이미 정지)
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
        if log["actions"] and t0 is not None:
            arr = [a for a in (list(cam.arrivals) if cam is not None else [])
                   if log["times"][0] - 1.0 <= a[0] - t0 <= log["times"][-1]]
            timing = {k: np.array(log[k], np.int64 if k == "cam_new" else np.float64) for k in TIMING_KEYS}
            timing["cam_times"] = np.array([a[0] - t0 for a in arr], np.float64)
            timing["cam_grab_ms"] = np.array([a[1] for a in arr], np.float64)
            timing["cam_decode_ms"] = np.array([a[2] for a in arr], np.float64)
            timing["cam_mode"] = np.array(json.dumps(cam.mode if cam is not None else {}))
            print_timing(timing, hz)
            nc = log["corners"][-1]
            print(f"\n[랩] 코너 {nc}개 = {nc // CORNERS_PER_LAP}바퀴 + {nc % CORNERS_PER_LAP}코너 | 종료 부저 "
                  + (f"{finish_time:.2f}s ({pol.finish_by})" if finish_time > 0 else "없음"))
            if not args.no_log or crash:
                os.makedirs(RUN_DIR, exist_ok=True)
                path = os.path.join(RUN_DIR, time.strftime("drive1130_%Y%m%d_%H%M%S") + f"_{end_reason}.npz")
                np.savez_compressed(
                    path, frames=np.array(log["frames"], np.uint8), actions=np.array(log["actions"], np.int64),
                    probs=np.array(log["probs"]), times=np.array(log["times"]), model=np.array(args.model),
                    end_reason=np.array(end_reason), crash=np.array(crash), end_time=np.array(log["times"][-1]),
                    hz=np.array(float(hz)), laps=np.array(args.laps), end_steps=np.array(pol.end_steps),
                    fallback=np.array(not args.no_fallback), beep=np.array(not args.no_beep),
                    start_beep_time=np.array(0.0), finish_time=np.array(finish_time),
                    finish_by=np.array(str(pol.finish_by)), speed=np.array(args.speed),
                    corner_starts=np.array(pol.corners.starts, np.int64),
                    **{k: np.array(log[k], np.int64) for k in LAP_KEYS}, **timing)
                print("주행 기록 저장:", path)
        print("종료: 모터 정지")


if __name__ == "__main__":
    main()
