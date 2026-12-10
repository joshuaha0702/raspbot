#!/usr/bin/env python3
# coding: utf-8
"""
W10 자율주행 — 2026-12-07 '2초 기억' 버전 (drive_policy_1207.py + 간격 두고 쌓기 모델 지원)

drive_policy_1207.py 와 카메라·각도·3바퀴 정책·화면 확인·키·안전장치는 모두 같고, 다른 점은 입력 프레임 고르기뿐
    - 모델 .json 에 frame_offsets 가 있으면 (notebooks/W10_train_span2s.py 로 학습한 span2s 모델)
      최근 history_frames(=61)장의 화면을 들고 있다가 [60, 39, 26, 17, 11, 7, 4, 2, 1, 0] 스텝 전 화면 10장을 넣음
      (30Hz 에서 가장 먼 장 = 2초 전. 최근은 촘촘히, 멀수록 듬성듬성). Enter 전에는 서 있는 화면으로 기록을 채움
    - frame_offsets 가 없는 예전 모델은 연속 stack장 (1207 과 똑같이 동작)
    - 모델을 안 적으면 model/w10_policy_span2s_*.onnx 중 가장 최근 것
    ※ span2s 모델을 drive_policy_1207.py 등 예전 스크립트로 돌리면 .json 의 stack(61) 과 ONNX 채널(30)이 안 맞아
      시작 전에 멈춤 (연속 10장으로 잘못 쌓아 달리는 일 방지)

아래는 drive_policy_1207.py 설명 그대로 (1207 이 drive_policy_30fps.py 와 다른 점)
    1. 카메라 640x480 MJPG 30fps  ← raspbot/laps 를 모은 수집 노트북(collect/week9)과 같은 모드
                                    (30fps.py 는 1280x720 이라 가로 화각이 넓고 화면 비율도 달라 학습 화면과 안 맞음)
    2. 카메라 각도 = --pan / --tilt (기본 90 / 20). 모델 .json 의 수집 각도(115 / 0)는 쓰지 않음
       ※ 서보 숫자와 실제 카메라 방향이 로봇마다·조립마다 다를 수 있음. 처음엔 --view-check 로
         학습 데이터 출발 화면과 비교하고 주행할 것 (아래 '화면 확인')
    3. (2초 버전) 모델을 안 적으면 model/w10_policy_span2s_*.onnx 중 가장 최근 것. 모델 목록은 --list
    4. TP1 3바퀴 정책: Enter = 시작 부저 + 바로 출발, 코너를 세어 3바퀴(코너 12개) 뒤 자동으로 종료 부저 + 정지

    Camera Thread : grab(프레임 받기) → retrieve(MJPG 디코딩) → 최신 프레임만 보관
    Main Loop (모델 .json 의 control_hz, 기본 모델은 30Hz):
        1. get_observation()   최신 프레임
        2. build_state()       32x32 RGB 기록에서 frame_offsets 장(또는 연속 stack장) 골라 -> (장수*3, 32, 32)
        3. inference_action()  onnxruntime 추론 -> 행동
        4. do_action()         수집 때와 같은 바퀴 속도로 구동
        5. time_sleep()        주기 유지
        + 랩 판정: 매 스텝 행동으로 코너 수를 세고 종료 부저 시점을 판단

3바퀴 정책 (TP1 규칙: 3바퀴 시간, 종료 부저 때 앞바퀴가 시작선에 걸치거나 넘어야 함, 부저는 프로그램이 자동으로)
    코너 세기  : '순 좌회전 시간'(좌 +, 우 -)이 0.25초(코너 하나 ≈ 0.53초의 절반쯤)에 닿으면 코너 1개.
                 직진이 0.15초 이어지면 순 좌회전을 0 으로 (직선의 짧은 보정 좌회전은 안 셈).
                 코너가 끝났다고 보는 조건 = 좌회전 아닌 행동 0.3초 (짧게 끊어 돈 코너는 0.5초까지 기다려 합침).
                 → 모두 '초' 단위라 제어 주기(7Hz·30Hz)가 바뀌어도 같은 뜻 (1130 은 7Hz 스텝 수 기준이었음)
                 값 근거: raspbot/laps 106개 기록(정지 프레임 뺀 사람 조작)에서 파일별 코너 수 95% 일치, 더 셈 0%
    종료 부저  : 코너 4×laps 개를 돈 뒤 '전진' 누적 0.6초 → 정지 + 종료 부저 (좌·우 보정 스텝은 안 더함)
                 근거: TP1 시뮬(7Hz)은 코너 사이 직선(사람 7Hz 기록 중앙 1.0초)에서 0.71초 = 앞바퀴가 선을 넘은 최소값.
                 30Hz 기록의 직선은 중앙 0.6~0.7초(사람 0.60, 모델 0.70)라 같은 비율이면 0.45~0.5초.
                 일찍 울리면 실격이라 긴 직선(최대 1.0초)까지 넘도록 0.6초. 직선이 이보다 짧으면 부저 전에
                 다음 코너를 돌아 안전망(늦은 부저, 유효)으로 끝남. ※ 30Hz 실물로는 아직 확인 안 됨 → --laps 1 로
                 부저 순간 앞바퀴 위치를 보고 --end-sec 조정
    안전망     : 부저 전에 코너를 하나 더 돌면 그 순간 늦은 부저 (시작선은 이미 지남, 유효). --no-fallback 이면 부저 없이 정지
    헷갈리면 덜 세는 쪽: 더 세면 조기부저 = 실격, 덜 세면 한 코너 늦은 부저 = 유효(조금 느림)
    --laps 0 이면 랩 판정 없이 계속 주행 (키·Ctrl+C·--max-sec 로 멈춤)

사용법 (로봇 SSH 터미널에서, 저장소 루트 = model/ 이 있는 폴더)
    sh /home/pi/project_demo/raspbot/killprocess.sh
    python3 drive/drive_policy_1207_2s.py --view-check                 # 화면 확인: 출발선에 놓고 실행 (바퀴 안 돎)
    python3 drive/drive_policy_1207_2s.py --no-move --no-beep --log    # 기본 모델로 판단·타이밍만 확인
    python3 drive/drive_policy_1207_2s.py --laps 1 --log               # 1바퀴 시험 (부저 순간 앞바퀴가 시작선을 넘었는지 확인)
    python3 drive/drive_policy_1207_2s.py --log                        # 3바퀴 (TP1)
    python3 drive/drive_policy_1207_2s.py --laps 0 --log               # 랩 판정 없이 계속 주행
    python3 drive/drive_policy_1207_2s.py --show runs/기록.npz          # 기록의 코너·부저·타이밍 요약
    python3 drive/drive_policy_1207_2s.py --pan 95 --tilt 15 --log     # 각도 바꿔 주행
    python3 drive/drive_policy_1207_2s.py --list                       # 모델 목록
    python3 drive/drive_policy_1207_2s.py model/다른모델.onnx --log     # 다른 모델

화면 확인 (--view-check, 바퀴는 안 돎)
    로봇을 수집 때처럼 출발선에 놓고 실행 → 지정한 pan/tilt 로 카메라를 돌린 뒤 2초 기다려 한 장 찍고
    runs/viewcheck_날짜_시각_pPAN_tTILT.png 에 [지금 화면 | 학습 데이터 출발 화면 평균 | 가장 비슷한 출발 화면들] 을 저장.
    model/view_ref_laps_hz30.npz (학습 데이터 각 바퀴의 첫 화면) 가 있으면 차이 점수도 출력:
      학습 데이터 출발 화면끼리의 차이는 보통 0.25, 90% 가 0.40 이하. 0.47 을 넘으면 각도가 다를 가능성이 큼.
      tilt(위아래) 차이는 점수에 잘 드러나지만 pan(좌우) 차이는 약하게 드러나므로 그림으로도 꼭 비교.
    --view-check --pan 80,90,100,115 --tilt 0,10,20 처럼 쉼표로 여러 값을 주면 조합마다 찍고 점수 순으로 출력
    기준 파일 만들기 (PC 에서, 저장소 루트): python drive/drive_policy_1207_2s.py --make-view-ref laps

키 (터미널에서)
    Enter      : 시작 부저 + 주행 시작 (처음 한 번. 기다리는 동안 서 있는 화면으로 이력을 채워 Enter 순간 바로 출발)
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
    --stack 10      입력 프레임 수 (frame_offsets 가 없는 예전 모델만. 생략 시 JSON의 stack, 없으면 ONNX 채널 수에서 계산)
    --pan 90        카메라 좌우 서보 각도 (기본 90)
    --tilt 20       카메라 상하 서보 각도 (기본 20)
    --laps 3        바퀴 수 (0 = 랩 판정 없음)
    --end-sec 0.6   마지막 코너 뒤 전진 몇 초에 종료 부저
    --no-fallback   코너를 하나 더 돌았을 때의 늦은 부저 끄기 (그때는 부저 없이 정지)
    --no-beep       부저 안 울림 (판단·기록은 그대로)
    --corner-min-sec 0.25 / --corner-gap-sec 0.3   코너 세기 기준 (실물 기록 보고 조정할 때만)
    --log           주행 기록을 runs/drive_날짜_시각_1207.npz 로 저장 (충돌이면 ..._1207_crash.npz)
                    저장 항목
                      frames/actions/probs/times      스텝별 32x32 화면·행동·확률·출발 후 시각
                      model/hz/end_reason/crash/end_time
                      stack, frame_offsets            모델 입력 프레임 수, 넣은 프레임이 몇 스텝 전인지
                      pan/tilt                        주행 때 쓴 카메라 서보 각도
                      corners/laps_done/fwd_after     스텝별 코너 수·완료 바퀴·마지막 코너 뒤 전진 누적 [s]
                      corner_starts, laps, end_sec, corner_params, finish_time(-1 = 없음), finish_by, beep
                    충돌(b)·종료 부저로 끝나면 --log 가 없어도 저장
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
    --show 파일     저장된 기록의 행동·코너·타이밍 요약만 출력 (drive_policy.py 로 만든 기록도 읽음).
                    지금 준 코너 기준(--corner-*)으로 다시 센 결과도 함께 출력 → 실물 기록으로 기준 조정
    --list          model/ 의 모델 목록
    --view-check    화면 확인 (위 설명)
    --make-view-ref 폴더   화면 확인 기준 파일 만들기 (PC, 학습에 쓴 lap_*.npz 폴더)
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

# 카메라: 640x480 MJPG 30fps = raspbot/laps 수집 노트북(collect/week9)과 같은 모드 (1280x720 아님)
CAM_W, CAM_H, CAM_FPS, CAM_FOURCC = 640, 480, 30, "MJPG"
CAMERA_STALE_S = 0.5
WATCHDOG_TIMEOUT_S = 0.5
LOG_SUFFIX = "_1207_2s"

DEFAULT_MODEL_GLOB = "model/w10_policy_span2s_*.onnx"   # notebooks/W10_train_span2s.py 로 학습한 2초 기억 모델


def default_model():
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, DEFAULT_MODEL_GLOB)), key=os.path.getmtime)
    return files[-1] if files else None
DEFAULT_PAN, DEFAULT_TILT = 90, 20
VIEW_REF = "model/view_ref_laps_hz30.npz"     # 화면 확인 기준 (학습 데이터 각 바퀴의 첫 화면)
VIEW_SETTLE_S = 2.0                           # 서보 이동·자동 노출이 자리잡을 때까지 기다리는 시간
VIEW_TYPICAL, VIEW_P90, VIEW_WARN = 0.25, 0.40, 0.47   # 학습 출발 화면끼리 최근접 차이: 중앙·90%·97%

# 랩 판정 (모두 초 단위, 위 설명 참고)
START_BEEP_S, END_BEEP_S = 0.3, 0.5           # 부저 길이 [s]
CORNERS_PER_LAP = 4
DEFAULT_LAPS = 3
DEFAULT_END_S = 0.6                           # 마지막 코너 뒤 전진 누적 [s] (근거는 맨 위 설명)
CORNER_MIN_S = 0.25                           # 순 좌회전이 이만큼 되면 코너 1개
CORNER_RESET_S = 0.15                         # 직진이 이만큼 이어지면 순 좌회전 0
CORNER_GAP_S = 0.30                           # 좌회전 아닌 행동이 이만큼 이어지면 코너 끝
CORNER_GAP_SHORT_S = 0.50                     # 짧게 돈 코너는 이만큼 기다려 이어지는 좌회전을 합침
CORNER_NET_FLOOR_S = 0.20                     # 오른쪽 보정으로 순 좌회전이 내려갈 수 있는 한도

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


# ===================== 전처리 (수집 노트북 preprocess 와 동일) =====================
def preprocess(frame_bgr):
    """(H, W, 3) BGR -> (3, 32, 32) RGB uint8"""
    img = cv2.resize(frame_bgr, (32, 32), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


# ===================== 화면 확인 (학습 데이터 출발 화면과 비교) =====================
def _norm_gray(frames_chw):
    """(N, 3, 32, 32) uint8 -> (N, 1024) 흑백을 화면마다 평균 0·표준편차 1 로 맞춤 (조명 밝기 차이 영향 줄임)"""
    g = np.asarray(frames_chw, np.float32).mean(1).reshape(len(frames_chw), -1)
    return (g - g.mean(1, keepdims=True)) / (g.std(1, keepdims=True) + 1e-6)


def _nearest_dist(g):
    """각 화면과 나머지 화면 중 가장 비슷한 것의 차이 (자기 자신 제외)"""
    out = np.empty(len(g))
    for i in range(len(g)):
        d = np.abs(g - g[i]).mean(1)
        d[i] = np.inf
        out[i] = d.min()
    return out


def make_view_ref(lap_dir):
    """학습에 쓴 lap_*.npz 의 첫 화면(출발 직전 서 있는 화면)을 모아 VIEW_REF 로 저장 (PC 에서 실행)"""
    if not os.path.isdir(lap_dir):
        lap_dir = os.path.join(PROJECT_ROOT, lap_dir)
    files = sorted(glob.glob(os.path.join(lap_dir, "lap_*.npz")))
    if not files:
        raise SystemExit(f"{lap_dir} 에 lap_*.npz 가 없습니다")
    firsts, names, cfgs = [], [], set()
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            firsts.append(d["frames"][0])
            names.append(os.path.basename(f))
            c = json.loads(str(d["config"]))
            cfgs.add((c.get("control_hz"), c.get("camera_pan"), c.get("camera_tilt")))
    firsts = np.array(firsts, np.uint8)
    nn = _nearest_dist(_norm_gray(firsts))
    out = os.path.join(PROJECT_ROOT, VIEW_REF)
    np.savez_compressed(out, frames=firsts, names=np.array(names), nn=nn,
                        collect=np.array(json.dumps(sorted(cfgs))))
    print(f"저장: {out}  ({len(files)}바퀴의 첫 화면, 수집 설정 (Hz, pan, tilt) = {sorted(cfgs)})")
    print(f"출발 화면끼리 최근접 차이: 중앙 {np.median(nn):.3f}, 90% {np.percentile(nn, 90):.3f}, "
          f"97% {np.percentile(nn, 97):.3f}")


def _tile(img_rgb, label, size=160):
    t = cv2.resize(img_rgb, (size, size), interpolation=cv2.INTER_NEAREST if img_rgb.shape[0] <= 32 else cv2.INTER_AREA)
    t = cv2.cvtColor(t, cv2.COLOR_RGB2BGR)
    cv2.rectangle(t, (0, 0), (size, 16), (0, 0, 0), -1)
    cv2.putText(t, label, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return np.pad(t, ((0, 0), (0, 4), (0, 0)), constant_values=255)


def save_view_png(frame_bgr, small_chw, ref_frames, near, dists, pan, tilt):
    tiles = [_tile(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), f"now full p{pan} t{tilt}"),
             _tile(small_chw.transpose(1, 2, 0), "now 32x32 (model input)")]
    if ref_frames is not None:
        tiles.append(_tile(ref_frames.astype(np.float32).mean(0).astype(np.uint8).transpose(1, 2, 0), "train start: mean"))
        tiles += [_tile(ref_frames[i].transpose(1, 2, 0), f"train start d={dists[i]:.2f}") for i in near]
    os.makedirs(RUN_DIR, exist_ok=True)
    path = os.path.join(RUN_DIR, time.strftime("viewcheck_%Y%m%d_%H%M%S") + f"_p{pan}_t{tilt}.png")
    ok, png = cv2.imencode(".png", np.concatenate(tiles, 1))   # imwrite 는 한글 경로(Windows)에서 조용히 실패함
    if ok:
        with open(path, "wb") as f:
            f.write(png.tobytes())
    return path if ok else "(그림 저장 실패)"


def view_check(args, pans, tilts):
    """pan/tilt 조합마다 카메라를 돌려 한 장 찍고, 학습 데이터 출발 화면과 비교 (바퀴는 안 돎)"""
    ref_frames, g_ref = None, None
    typ, p90, warn = VIEW_TYPICAL, VIEW_P90, VIEW_WARN
    ref_path = os.path.join(PROJECT_ROOT, VIEW_REF)
    if os.path.exists(ref_path):
        with np.load(ref_path) as r:
            ref_frames = r["frames"]
            if "nn" in r.files:
                typ, p90, warn = (float(v) for v in np.percentile(r["nn"], [50, 90, 97]))
        g_ref = _norm_gray(ref_frames)
        print(f"기준: {VIEW_REF} ({len(ref_frames)}장). 학습 출발 화면끼리 차이 = 보통 {typ:.2f}, 90% {p90:.2f} 이하")
    else:
        print(f"[알림] 기준 파일 {VIEW_REF} 가 없어 점수 없이 사진만 저장합니다 (PC 에서 --make-view-ref laps 로 만들어 함께 올리기)")
    print("로봇을 수집 때처럼 출발선에 놓았는지 확인하세요. 바퀴는 돌지 않습니다.\n")
    robot, cam, results = None, None, []
    try:
        robot = Robot(args.dry_run, move=False)
        cam = Camera(fake=args.fake_camera, buffers=args.camera_buffers)
        cam.start()
        for pan in pans:
            for tilt in tilts:
                robot.set_camera(pan, tilt)
                time.sleep(VIEW_SETTLE_S)
                frame, t_frame, _, _ = cam.snapshot()
                if frame is None or time.monotonic() - t_frame > CAMERA_STALE_S:
                    raise RuntimeError("카메라 영상이 들어오지 않습니다")
                small = preprocess(frame)
                score, near, dists = None, [], None
                if g_ref is not None:
                    dists = np.abs(g_ref - _norm_gray(small[None])).mean(1)
                    near = list(np.argsort(dists)[:4])
                    score = float(dists[near[0]])
                path = save_view_png(frame, small, ref_frames, near, dists, pan, tilt)
                results.append((pan, tilt, score, path))
                if score is None:
                    verdict = ""
                elif score <= p90:
                    verdict = "학습 출발 화면 범위 안"
                elif score <= warn:
                    verdict = "경계 (그림으로 확인)"
                else:
                    verdict = "다름 → 각도가 다를 가능성 큼"
                print(f"pan {pan:3d} / tilt {tilt:3d}  "
                      + (f"차이 {score:.3f}  {verdict}  " if score is not None else "") + path)
    except (KeyboardInterrupt, SystemExit) as e:
        print(f"\n중단 ({type(e).__name__})")
    finally:
        if robot is not None:
            robot.stop()
        if cam is not None:
            cam.close()
    scored = [r for r in results if r[2] is not None]
    if len(scored) > 1:
        print("\n차이가 작은 순 (pan, tilt, 차이):")
        for pan, tilt, score, _ in sorted(scored, key=lambda r: r[2]):
            print(f"  pan {pan:3d} / tilt {tilt:3d}  {score:.3f}")
    print("\n※ pan(좌우) 차이는 점수에 약하게 드러납니다. 저장된 그림에서 벽·바닥 경계 위치를 꼭 눈으로 비교하세요.")


# ===================== 랩(코너) 세기 — 초 단위 (TP1 tp1_policy.CornerCounter 의 순 좌회전 방식) =====================
class CornerCounter:
    """순 좌회전 시간(좌 +dt, 우 -dt, 직진(정지 포함)이 reset_s 이어지면 0)이 min_s 에 닿으면 코너 1개.
    → 오른쪽으로 흔들렸다 되돌린 동작(R..L..)은 순 회전이 작아 코너로 안 셈. 직진이 잠깐 끼어도 이어서 셈.
    코너가 끝났다고 보는 조건 = 좌회전 아닌 행동 gap_s 이어짐. 단 좌회전이 min_s 언저리뿐인 '짧은 코너'는
    gap_short_s 까지 기다리고, 그 안에 좌회전이 다시 나오면 같은 코너로 합침 (헷갈리면 덜 세는 쪽).
    starts[i] = i+1 번째 코너의 첫 좌회전 스텝 번호."""

    def __init__(self, dt, min_s=CORNER_MIN_S, reset_s=CORNER_RESET_S, gap_s=CORNER_GAP_S,
                 gap_short_s=CORNER_GAP_SHORT_S, net_floor_s=CORNER_NET_FLOOR_S):
        self.dt, self.eps = dt, dt / 2                 # eps: 스텝 수로 떨어지는 경계(예 7Hz 3스텝)를 확실히 포함
        self.min_s, self.reset_s, self.gap_s = min_s, reset_s, gap_s
        self.gap_short_s, self.net_floor_s = gap_short_s, net_floor_s
        self.reset()

    def params(self):
        return dict(min_s=self.min_s, reset_s=self.reset_s, gap_s=self.gap_s, gap_short_s=self.gap_short_s,
                    net_floor_s=self.net_floor_s)

    def reset(self):
        self.count, self.turning, self.nonleft, self.corner_t = 0, False, 0.0, 0.0
        self.net, self.post, self.straight = 0.0, 0.0, 0.0   # 순 좌회전 / 코너 뒤 순 회전 / 연속 직진 시간
        self.i, self.run_start, self.starts = -1, -1, []

    def _turn(self, val, a):
        if a == LEFT:
            self.straight = 0.0
            return val + self.dt
        if a == RIGHT:
            self.straight = 0.0
            return max(val - self.dt, -self.net_floor_s)
        self.straight += self.dt
        return 0.0 if self.straight >= self.reset_s - self.eps else val

    def update(self, a):
        """한 스텝 반영. 이 스텝에서 새 코너가 확정되면 True"""
        self.i += 1
        if self.turning:
            if a == LEFT:
                self.nonleft, self.post, self.straight = 0.0, 0.0, 0.0
                self.corner_t += self.dt
            else:
                self.nonleft += self.dt
                self.post = min(self._turn(self.post, a), 0.0)   # 코너 뒤 오른쪽 보정은 다음 코너 셈에서 뺌
                need = self.gap_short_s if self.corner_t <= self.min_s + self.eps else self.gap_s
                if self.nonleft >= need - self.eps:
                    self.turning, self.net = False, self.post
            return False
        if a == LEFT and self.net <= 0:
            self.run_start = self.i
        self.net = self._turn(self.net, a)
        if self.net >= self.min_s - self.eps:
            self.count += 1
            self.starts.append(self.run_start)
            self.turning, self.nonleft, self.corner_t, self.post, self.straight = True, 0.0, self.net, 0.0, 0.0
            return True
        return False


class LapJudge:
    """매 스텝 행동 → 코너 수·완료 바퀴·종료 판단. laps=0 이면 코너만 세고 종료 판단은 안 함"""

    def __init__(self, hz, laps=DEFAULT_LAPS, end_s=DEFAULT_END_S, fallback=True, **corner_kw):
        self.dt = 1.0 / hz
        self.laps, self.target, self.end_s, self.fallback = laps, CORNERS_PER_LAP * laps, end_s, fallback
        self.corners = CornerCounter(self.dt, **corner_kw)
        self.done, self.finish_by, self.fwd_after = None, None, -1.0

    def update(self, action):
        """-> (event, corners, laps_done, fwd_after).  event: None / 'corner' / 'finish' / 'overrun'"""
        event = None
        prev = self.corners.count
        if self.corners.update(action):
            event = "corner"
            if self.target and self.corners.count > self.target:   # 부저 전에 코너를 하나 더 돔 = 이미 시작선을 지남
                if self.fallback:
                    self.done, event, self.finish_by = "finish", "finish", "fallback"   # 늦은 부저 (유효)
                else:
                    self.done, event = "overrun", "overrun"                          # 부저 없이 정지
        if self.target and self.corners.count >= self.target and not self.done:
            # 마지막 코너 뒤 전진 누적: 코너를 도는 중의 좌회전은 처음부터, 직선의 짧은 보정 좌·우회전은 그냥 안 셈
            if prev < self.target or (action == LEFT and self.corners.turning):
                self.fwd_after = 0.0
            elif action == FWD:
                self.fwd_after += self.dt
            if self.fwd_after >= self.end_s - self.dt / 2:
                self.done, event, self.finish_by = "finish", "finish", "steps"
        return event, self.corners.count, self.corners.count // CORNERS_PER_LAP, self.fwd_after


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

    def beep(self, on):
        if not self.beep_ok and on:
            return
        try:
            with self.lock:
                self.bot.Ctrl_BEEP_Switch(1 if on else 0)
        except Exception as e:
            print("부저 명령 실패:", e)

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
LAP_KEYS = ["corners", "laps_done", "fwd_after"]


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


def _corner_lines(times, corners):
    cs = np.where(np.diff(np.r_[0, corners]) > 0)[0]
    out = "  코너 확정 시각: " + (", ".join(f"{float(times[i]):.1f}" for i in cs) or "없음")
    ls = [i for i in cs if int(corners[i]) % CORNERS_PER_LAP == 0]
    if ls:
        out += "\n  바퀴 완료(4번째 코너) 시각: " + ", ".join(f"{float(times[i]):.1f}" for i in ls)
    return out


def show_log(path, laps=DEFAULT_LAPS, end_s=DEFAULT_END_S, corner_kw=None):
    with np.load(path) as rec:
        d = {k: rec[k] for k in rec.files if k != "frames"}
    a = d["actions"]
    hz = float(d["hz"]) if "hz" in d else 7.0
    print(f"{path}: {len(a)}스텝, {float(d['times'][-1]):.1f}s, 모델 {d.get('model')}, "
          f"종료 이유 {d.get('end_reason', '-')}")
    if "pan" in d:
        print(f"  카메라 pan {int(d['pan'])} / tilt {int(d['tilt'])}")
    print("행동 횟수: " + ", ".join(f"{NAMES[i]} {int(np.sum(a == i))}" for i in range(4)))
    if "corners" in d and len(d["corners"]):
        ft = float(d.get("finish_time", -1))
        nc = int(d["corners"][-1])
        print(f"\n[랩 — 주행 때 판정]  목표 {int(d.get('laps', 0))}바퀴 | 코너 {nc}개 = {nc // CORNERS_PER_LAP}바퀴 + "
              f"{nc % CORNERS_PER_LAP}코너 | 종료 부저 " + (f"{ft:.2f}s ({d.get('finish_by')})" if ft > 0 else "없음")
              + f" | 전진 {float(d.get('end_sec', 0)):.2f}s" + ("" if bool(d.get("beep", True)) else " (부저 꺼짐)"))
        if "corner_params" in d:
            print(f"  코너 기준: {d['corner_params']}")
        print(_corner_lines(d["times"], d["corners"]))
    # 지금 기준으로 다시 세기 (기록의 행동만 씀 → 기준을 바꿔 가며 실물 기록에 맞춰 볼 수 있음)
    judge = LapJudge(hz, laps=laps, end_s=end_s, **(corner_kw or {}))
    corners, fin = [], -1
    for i, act in enumerate(a):
        ev, c, _, _ = judge.update(int(act))
        corners.append(c)
        if ev == "finish" and fin < 0:
            fin = i
    nc = corners[-1] if corners else 0
    print(f"\n[랩 — 지금 기준으로 다시 셈]  {judge.corners.params()}, 전진 {end_s:.2f}s")
    print(f"  코너 {nc}개 = {nc // CORNERS_PER_LAP}바퀴 + {nc % CORNERS_PER_LAP}코너 | {laps}바퀴 종료 부저 "
          + (f"{float(d['times'][fin]):.2f}s ({judge.finish_by})" if fin >= 0 else "없음"))
    print(_corner_lines(d["times"], np.array(corners)))
    print_timing(d, hz)


def _raise_exit(signum, frame):
    raise SystemExit(f"signal {signum}")


def list_models():
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "model", "*.onnx")) + glob.glob("*.onnx"))
    print(f"모델을 안 적으면 {DEFAULT_MODEL_GLOB} 중 가장 최근 것({default_model()})을 씁니다. "
          "다른 모델 예: python3 drive/drive_policy_1207_2s.py model/모델.onnx --no-move\n"
          "※ 이 스크립트는 카메라를 640x480 으로 엽니다 = raspbot/laps(30Hz) 수집 모드. 다른 데이터로 학습한 모델은 수집 모드 확인\n")
    for p in files:
        cfg = os.path.splitext(p)[0] + ".json"
        if os.path.exists(cfg):
            c = json.load(open(cfg, encoding="utf-8"))
            fo = c.get("frame_offsets")
            print(f"  {p:<36} {c.get('control_hz')}Hz  "
                  + (f"{len(fo)}장 (최대 {max(fo)}스텝 전)" if fo else f"연속 {c.get('stack')}장")
                  + f"  best epoch {c.get('best_epoch')}  val 균형정확도 {c.get('val_balanced_acc')}%")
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
    ap.add_argument("--pan", default=str(DEFAULT_PAN), help=f"카메라 좌우 서보 각도 (기본 {DEFAULT_PAN}). "
                    "--view-check 에서는 80,90,100 처럼 여러 개")
    ap.add_argument("--tilt", default=str(DEFAULT_TILT), help=f"카메라 상하 서보 각도 (기본 {DEFAULT_TILT}). "
                    "--view-check 에서는 여러 개")
    ap.add_argument("--list", action="store_true", help="모델 목록")
    ap.add_argument("--view-check", action="store_true", help="화면 확인 (바퀴 안 돎)")
    ap.add_argument("--make-view-ref", metavar="LAP_DIR", help="화면 확인 기준 파일 만들기 (PC, 예: laps)")
    ap.add_argument("--laps", type=int, default=DEFAULT_LAPS, help=f"바퀴 수 (기본 {DEFAULT_LAPS}, 0 = 랩 판정 없음)")
    ap.add_argument("--end-sec", type=float, default=DEFAULT_END_S,
                    help=f"마지막 코너 뒤 전진 몇 초에 종료 부저 (기본 {DEFAULT_END_S})")
    ap.add_argument("--no-fallback", action="store_true", help="코너를 하나 더 돌았을 때 늦은 부저 대신 부저 없이 정지")
    ap.add_argument("--no-beep", action="store_true", help="부저 안 울림 (판단·기록은 그대로)")
    ap.add_argument("--corner-min-sec", type=float, default=CORNER_MIN_S,
                    help=f"순 좌회전이 이만큼 되면 코너 1개 (기본 {CORNER_MIN_S})")
    ap.add_argument("--corner-gap-sec", type=float, default=CORNER_GAP_S,
                    help=f"좌회전 아닌 행동이 이만큼 이어지면 코너 끝 (기본 {CORNER_GAP_S})")
    args = ap.parse_args()
    if args.laps < 0 or args.end_sec < 0 or args.corner_min_sec <= 0 or args.corner_gap_sec <= 0:
        ap.error("--laps, --end-sec 는 0 이상, --corner-* 는 0 보다 커야 합니다")
    corner_kw = dict(min_s=args.corner_min_sec, gap_s=args.corner_gap_sec,
                     gap_short_s=max(CORNER_GAP_SHORT_S, args.corner_gap_sec))

    try:
        pans = [int(v) for v in str(args.pan).split(",") if v.strip()]
        tilts = [int(v) for v in str(args.tilt).split(",") if v.strip()]
    except ValueError:
        ap.error("--pan / --tilt 는 정수 (화면 확인은 쉼표로 여러 개)")
    if not pans or not tilts or not all(0 <= v <= 180 for v in pans) or not all(0 <= v <= 110 for v in tilts):
        ap.error("pan 은 0~180, tilt 는 0~110")

    if args.show:
        if not os.path.exists(args.show):
            args.show = os.path.join(PROJECT_ROOT, args.show)
        show_log(args.show, laps=args.laps or DEFAULT_LAPS, end_s=args.end_sec, corner_kw=corner_kw)
        return
    if args.list:
        list_models()
        return
    if args.make_view_ref:
        make_view_ref(args.make_view_ref)
        return
    if args.view_check:
        view_check(args, pans, tilts)
        return
    if len(pans) != 1 or len(tilts) != 1:
        ap.error("주행할 때는 --pan / --tilt 에 값을 하나씩만 주세요")
    pan, tilt = pans[0], tilts[0]

    args.model = args.model or default_model() or ""
    if not os.path.exists(args.model):
        args.model = os.path.join(PROJECT_ROOT, args.model)
    if not os.path.exists(args.model):
        print(f"모델 파일이 없습니다: {args.model}\n")
        list_models()
        return
    cfg_path = os.path.splitext(args.model)[0] + ".json"
    cfg = json.load(open(cfg_path, encoding="utf-8"))
    cc = cfg.get("collect_config", {})
    hz = cfg.get("control_hz") or cc.get("control_hz") or 10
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
    offsets = cfg.get("frame_offsets")
    if offsets is not None:                            # 간격 두고 쌓기 모델 (span2s)
        if args.stack is not None:
            ap.error("이 모델은 .json 의 frame_offsets 로 프레임을 고릅니다. --stack 은 쓸 수 없습니다")
        offsets = [int(o) for o in offsets]
        if not offsets or min(offsets) < 0 or offsets != sorted(offsets, reverse=True) or offsets[-1] != 0:
            ap.error(f"frame_offsets 는 오래된→최신 순서의 0 이상 정수이고 마지막이 0 이어야 합니다: {offsets}")
        stack = len(offsets)
    else:                                              # 예전 모델: 연속 stack장
        stack = args.stack if args.stack is not None else cfg.get("stack")
        if stack is None:
            stack = channels // 3 if isinstance(channels, int) and channels > 0 and channels % 3 == 0 else 5
        if isinstance(stack, bool) or not isinstance(stack, int) or stack < 1:
            ap.error("stack은 1 이상의 정수여야 합니다")
        offsets = list(range(stack - 1, -1, -1))
    if isinstance(channels, int) and channels != stack * 3:
        ap.error(f"입력 {stack}장은 {stack * 3}채널이지만 ONNX 입력은 {channels}채널입니다. 모델과 맞추세요")
    window = max(offsets) + 1                          # 들고 있을 화면 수 (가장 먼 장까지)
    allowed = [a for a in (FWD, RIGHT, LEFT, STOP) if not (drop_stop and a == STOP)]

    print(f"모델 {args.model}  ({hz}Hz, val 균형정확도 {cfg.get('val_balanced_acc')}%)")
    print(f"입력: {stack}장 = {offsets} 스텝 전 (가장 먼 장 {max(offsets) / hz:.2f}초 전, 기록 {window}장 보관)")
    print(f"카메라 pan {pan} / tilt {tilt}  (모델 .json 의 수집 기록값 pan {cc.get('camera_pan')} / "
          f"tilt {cc.get('camera_tilt')} 는 쓰지 않음),  {CAM_W}x{CAM_H} {CAM_FOURCC}")
    print(f"바퀴: 전진 {sf:.0f}, 회전 바깥 {so:.0f} / 안쪽 {si:.0f}"
          + ("  (정지는 학습 안 됨 → 선택지에서 제외)" if drop_stop else ""))
    judge = LapJudge(hz, laps=args.laps, end_s=args.end_sec, fallback=not args.no_fallback, **corner_kw)
    if args.laps:
        print(f"랩: {args.laps}바퀴 (코너 {judge.target}개), 종료 부저 = 코너 {judge.target}개 뒤 전진 {args.end_sec:.2f}초"
              + ("" if args.no_fallback else f"  (못 울리면 {judge.target + 1}번째 코너에서 늦은 부저)")
              + ("  | 부저 꺼짐 (--no-beep)" if args.no_beep else ""))
        print(f"코너 기준: {judge.corners.params()}")
    else:
        print("랩 판정 없음 (--laps 0): 코너만 세고 키·Ctrl+C·--max-sec 로 멈춤")
    if args.no_move:
        print("※ --no-move: 모터는 돌지 않고 판단만 출력합니다 (바퀴가 안 돌아 코너·부저 판정은 실제와 다름)")

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _raise_exit)

    robot, cam, keys, wd, buzzer = None, None, Keys(), None, None
    log = {"frames": [], "actions": [], "probs": [], "times": []}
    log.update({k: [] for k in TIMING_KEYS + LAP_KEYS})
    t0, finish_time = None, -1.0
    end_reason = "error"                               # 정상 경로에서 덮어씀. 예외로 끝나면 error 로 남음
    period = 1.0 / hz
    try:
        robot = Robot(args.dry_run, move=not args.no_move, beep=not args.no_beep)
        buzzer = Buzzer(robot)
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

        # 출발 전: 서 있는 화면으로 이력을 채움 (Enter 기다리는 동안 제어 주기마다 계속 → Enter 순간 바로 출발)
        frames = deque(maxlen=max(window - 1, 1))
        if keys.ok:
            print("\n로봇을 시작선에 놓고 Enter 를 누르면 " + ("시작 부저와 함께 " if args.laps else "")
                  + "출발합니다 (다른 키 = 종료)")
            next_idle = time.monotonic()
            while True:
                k = keys.pressed(0.01)
                if wd:
                    wd.stdin.write(b"."); wd.stdin.flush()
                if time.monotonic() >= next_idle:
                    frames.append(preprocess(cam.latest()[0]))
                    next_idle += period
                if k and k in (b"\n", b"\r"):
                    break
                if k:
                    print("시작 전 종료")
                    end_reason = "key"
                    return
        else:
            for _ in range(min(stack, window) - 1):
                frames.append(preprocess(cam.latest()[0]))
                time.sleep(period)
        frames = deque(frames, maxlen=window)
        while len(frames) < window - 1:                 # 기록이 모자라면 가장 오래된(서 있는) 화면으로 채움
            frames.appendleft(frames[0] if frames else preprocess(cam.latest()[0]))

        keys.flush()
        if args.laps:
            buzzer.beep(START_BEEP_S)                   # 시작 부저 (Enter = 사람의 시작 지시)
        t0 = time.monotonic()
        print("출발!" + (" (시작 부저)" if args.laps else "") + "  b: 충돌로 기록하고 정지 / 아무 키: 정지")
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
            x = np.stack([frames[-1 - o] for o in offsets]).astype(np.float32).reshape(1, stack * 3, 32, 32) / 255.0
            # 3. inference
            t_i = time.perf_counter()
            logits = sess.run(None, {in_name: x})[0][0]
            infer_ms = (time.perf_counter() - t_i) * 1000
            p = np.exp(logits - logits.max()); p /= p.sum()
            action = max(allowed, key=lambda a: logits[a])
            # 3-1. 랩 판정 (코너 수·종료 부저)
            event, n_corner, n_lap, fwd_after = judge.update(action)
            # 4. do_action  (종료면 먼저 정지하고 바로 종료 부저)
            t_w = time.perf_counter()
            if event == "finish":
                robot.stop()
                buzzer.beep(END_BEEP_S)
                finish_time = time.monotonic() - t0
            elif event == "overrun":
                robot.stop()
            else:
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
            for k, v in zip(LAP_KEYS, (n_corner, n_lap, fwd_after)):
                log[k].append(v)
            if event == "corner":
                print(f"\n  코너 {n_corner}" + (f"/{judge.target}" if judge.target else "") + f"  ({now - t0:.1f}s)"
                      + (f"  → {n_corner // CORNERS_PER_LAP}바퀴째 마지막 코너" if n_corner % CORNERS_PER_LAP == 0 else ""))
            print(f"\r{now - t0:6.1f}s  {NAMES[action]:<4}  "
                  f"전진 {p[FWD]:.2f}  우 {p[RIGHT]:.2f}  좌 {p[LEFT]:.2f}  "
                  + (f"| 바퀴 {n_lap}/{args.laps} 코너 {n_corner}/{judge.target} 전진후 {max(fwd_after, 0):.2f}s "
                     if args.laps else f"| 코너 {n_corner} ")
                  + f"| 루프 {loop_dt * 1000:4.0f}ms 추론 {infer_ms:4.1f}ms 프레임 {frame_age * 1000:3.0f}ms "
                  f"카메라 {cam.recent_hz():4.1f}Hz | 주기 초과 {overrun}  ",
                  end="", flush=True)
            if event == "finish":
                print(f"\n\n종료 부저! {args.laps}바퀴 {finish_time:.2f}s  (이유: "
                      + ("마지막 코너 뒤 전진" if judge.finish_by == "steps" else "코너 하나 더 돎 → 늦은 부저") + ")")
                end_reason = "finish"
                break
            if event == "overrun":
                print(f"\n\n부저 없이 {judge.target + 1}번째 코너 → 정지 (--no-fallback)")
                end_reason = "overrun"
                break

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
            nc = log["corners"][-1]
            print(f"\n[랩] 코너 {nc}개 = {nc // CORNERS_PER_LAP}바퀴 + {nc % CORNERS_PER_LAP}코너 | 종료 부저 "
                  + (f"{finish_time:.2f}s ({judge.finish_by})" if finish_time > 0 else "없음"))
        if (args.log or crash or end_reason in ("finish", "overrun")) and timing is not None:
            os.makedirs(RUN_DIR, exist_ok=True)
            tag = f"_{end_reason}" if end_reason in ("crash", "finish", "overrun") else ""
            path = os.path.join(RUN_DIR, time.strftime("drive_%Y%m%d_%H%M%S") + LOG_SUFFIX + tag + ".npz")
            np.savez_compressed(path, frames=np.array(log["frames"], np.uint8),
                                actions=np.array(log["actions"], np.int64), probs=np.array(log["probs"]),
                                times=np.array(log["times"]), model=np.array(args.model),
                                end_reason=np.array(end_reason), crash=np.array(crash),
                                end_time=np.array(log["times"][-1]), hz=np.array(float(hz)),
                                stack=np.array(stack), frame_offsets=np.array(offsets, np.int64),
                                pan=np.array(pan), tilt=np.array(tilt),
                                laps=np.array(args.laps), end_sec=np.array(args.end_sec),
                                fallback=np.array(not args.no_fallback), beep=np.array(not args.no_beep),
                                corner_params=np.array(json.dumps(judge.corners.params())),
                                corner_starts=np.array(judge.corners.starts, np.int64),
                                finish_time=np.array(finish_time), finish_by=np.array(str(judge.finish_by)),
                                corners=np.array(log["corners"], np.int64),
                                laps_done=np.array(log["laps_done"], np.int64),
                                fwd_after=np.array(log["fwd_after"], np.float64), **timing)
            print("주행 기록 저장:", path, f"(종료 이유: {end_reason})")
        print("종료: 모터 정지")


if __name__ == "__main__":
    main()
