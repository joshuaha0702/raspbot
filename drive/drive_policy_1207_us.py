#!/usr/bin/env python3
# coding: utf-8
"""
W10 자율주행 — 2026-12-07 '이미지 + 초음파' 버전 (drive_policy_1207_2s.py + 초음파 입력 모델 지원)

대상 모델: notebooks/W10_train_us_fusion.py 가 내보낸 이미지+초음파 모델 (입력 2개: image, ultrasonic)
    예: model/spd100.onnx (전진 100 으로 모은 데이터), model/spd200.onnx (전진 200). 같은 이름의 .json 이 항상 같이 있어야 함
    학습 데이터 = 로봇 ~/Week9/laps 의 lap_060 부터 (카메라 pan 135 · tilt 20 · 30Hz · 차체 앞 초음파 [mm])

drive_policy_1207_2s.py 와 3바퀴 정책·화면 확인·키·안전장치는 같고, 다른 점은
    1. 초음파: 시작할 때 센서를 켜고(Ctrl_Ulatist_Switch(1)) 제어 주기마다 거리 [mm] 를 읽음
       (수집 노트북과 같은 방식: read_data_array(0x1b)<<8 | read_data_array(0x1a), 읽기 실패 = -1). 끝나면 끔
    2. 초음파 거르기 = 학습 스크립트의 UltrasonicFilter 와 같은 클래스:
       실패(-1) → 직전 정상값(아직 없으면 1000mm) → 최근 3개 중앙값 → 0~1000mm 로 자르기 → /1000
       (중앙값 개수·자르는 값은 모델 .json 의 ultrasonic_preprocess 를 따름)
    3. 모델 입력: 화면은 .json 의 frame_offsets, 초음파는 ultrasonic_offsets 스텝 전 값
       (기본 둘 다 60,39,26,17,11,7,4,2,1,0 = 30Hz 에서 2초). Enter 전 서 있는 동안에도 매 주기 화면·초음파를 기록에 넣음
    4. 카메라 각도 기본값 = 모델 .json 의 수집 각도 (새 데이터는 pan 135 / tilt 20). --pan / --tilt 로 바꿀 수 있음
       ※ 서보 숫자와 실제 방향이 다를 수 있으니 처음엔 --view-check 로 학습 데이터 출발 화면과 비교
    5. 모델을 안 적으면 model/ 의 이미지+초음파 모델(.json 에 ultrasonic_offsets 가 있는 것) 중 가장 최근 파일.
       여러 개면 어느 것을 골랐는지 출력하니 Enter 전에 확인 (속도가 다른 모델이 섞여 있으면 model/spd200.onnx 처럼 적는 것이 안전).
       입력 1개짜리 예전 모델(span2s·연속 stack)도 돌릴 수 있음
       (그때는 초음파를 모델에 넣지 않음. --us-log 를 주면 읽어서 기록만 함)
    6. --replay: 로봇 없이 PC 에서, 녹화된 바퀴(lap_*.npz)를 주행 루프와 같은 입력 만들기 코드에 한 스텝씩 넣어
       모델 판단을 사람 조작과 비교 (학습 직후, 로봇에 올리기 전에 확인하는 용도)
    7. 부저를 '상태'로 다룸 (12-07 실물에서 좌회전 출발 때 시작 부저가 안 들리고, 가끔 부저가 안 꺼지던 문제 대응):
       울려야 하는 동안에는 제어 주기마다 모터 명령 뒤에 '켜기'를 다시 보내고, 끝나면 '끄기'를 여러 주기 다시 보냄.
       종료 부저는 정지 뒤 0.5초 동안 '켜기'를 계속 보내다 끄고, 프로그램이 끝날 때 보드에 보내는 마지막 명령은 '부저 끄기'.
       (예전에는 켜기·끄기를 한 번씩만 보내서 보드가 그 한 번을 놓치면 안 울리거나 계속 울렸음. 원인은 보드 쪽이라
        확정하지 못했고, --beep-test 로 어떤 조건에서 그러는지 귀로 확인할 수 있음)
    ※ 거리 기준 안전장치(가까우면 전진 금지 같은 규칙)는 넣지 않았음. 초음파 원시값·걸러진 값을 기록에 남기므로
      실물 기록을 보고 정할 것
    ※ 이미지+초음파 모델을 예전 스크립트로 돌리면: drive_policy_1207.py 는 시작 전에 멈추고(.json stack 61 ≠ 채널 30),
      drive_policy_1207_2s.py 는 Enter 뒤 첫 추론에서 오류로 멈춤 (바퀴가 돌기 전)

    카메라 640x480 MJPG 30fps = 수집 노트북과 같은 모드
    TP1 3바퀴 정책: Enter = 시작 부저 + 바로 출발, 코너를 세어 3바퀴(코너 12개) 뒤 자동으로 종료 부저 + 정지

    Camera Thread : grab(프레임 받기) → retrieve(MJPG 디코딩) → 최신 프레임만 보관
    Main Loop (모델 .json 의 control_hz, 기본 모델은 30Hz):
        1. get_observation()   최신 프레임
        1-1. 초음파 읽기       차체 앞 거리 [mm] (실패 -1) → 거르기 → 기록
        2. build_state()       화면 기록에서 frame_offsets 장 -> (장수*3, 32, 32), 초음파 기록에서 ultrasonic_offsets 개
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
    ※ 위 숫자(0.25초 / 0.3초 / 종료 0.6초)는 전진 속도 100 으로 모은 데이터 기준.
      전진 속도 200 으로 모은 데이터의 모델(.json 의 speed_forward 가 150 이상)이면 자동으로
      코너 인정 0.35초 / 코너 끝 0.07초 / 종료 전진 0.3초 를 씀 (직선이 0.2~0.5초로 짧아 0.3초 기준이면 코너를 합쳐 덜 셈).
      spd200 수집 데이터 64바퀴로 정한 값이고 실물로는 미확인 → --laps 1 로 먼저 확인, 필요하면 --corner-* / --end-sec 로 조정

사용법 (로봇 SSH 터미널에서, 저장소 루트 = model/ 이 있는 폴더)
    sh /home/pi/project_demo/raspbot/killprocess.sh
    python3 drive/drive_policy_1207_us.py --view-check                 # 화면·초음파 확인: 출발선에 놓고 실행 (바퀴 안 돎)
    python3 drive/drive_policy_1207_us.py --beep-test                  # 부저 시험 4단계 (바퀴 안 돎, 약 10초)
    python3 drive/drive_policy_1207_us.py --no-move --no-beep --log    # 기본 모델로 판단·타이밍만 확인
    python3 drive/drive_policy_1207_us.py --laps 1 --log               # 1바퀴 시험 (부저 순간 앞바퀴가 시작선을 넘었는지 확인)
    python3 drive/drive_policy_1207_us.py --log                        # 3바퀴 (TP1)
    python3 drive/drive_policy_1207_us.py --laps 0 --log               # 랩 판정 없이 계속 주행
    python3 drive/drive_policy_1207_us.py --show runs/기록.npz          # 기록의 코너·부저·초음파·타이밍 요약
    python3 drive/drive_policy_1207_us.py --pan 130 --log              # 각도 바꿔 주행
    python3 drive/drive_policy_1207_us.py --list                       # 모델 목록
    python3 drive/drive_policy_1207_us.py model/다른모델.onnx --log     # 다른 모델

PC 에서 (로봇 없이, 저장소 루트)
    python drive/drive_policy_1207_us.py --replay val                  # 모델이 학습 때 보지 않은 검증 바퀴에 모델을 돌려 사람 조작과 비교
    python drive/drive_policy_1207_us.py --replay laps_us              # 폴더의 lap_060 이후 바퀴 전부 (학습에 쓴 바퀴 포함 → 점수가 높게 나옴)
    python drive/drive_policy_1207_us.py --replay laps_us/lap_060_tilt20_spd100_hz30.npz    # 한 바퀴 (행동 순서도 출력)
    python drive/drive_policy_1207_us.py --dry-run --fake-camera --no-move --max-sec 3      # 가짜 로봇·카메라·초음파로 루프만 확인

화면 확인 (--view-check, 바퀴는 안 돎)
    로봇을 수집 때처럼 출발선에 놓고 실행 → 지정한 pan/tilt 로 카메라를 돌린 뒤 2초 기다려 한 장 찍고
    runs/viewcheck_날짜_시각_pPAN_tTILT.png 에 [지금 화면 | 학습 데이터 출발 화면 평균 | 가장 비슷한 출발 화면들] 을 저장.
    model/view_ref_laps_us.npz (학습 데이터 각 바퀴의 첫 화면) 가 있으면 차이 점수도 출력:
      판정 기준은 기준 파일 안의 '학습 출발 화면끼리의 차이'(중앙·90%·97%)로 정함. 97% 를 넘으면 각도가 다를 가능성이 큼.
      tilt(위아래) 차이는 점수에 잘 드러나지만 pan(좌우) 차이는 약하게 드러나므로 그림으로도 꼭 비교.
    차체 앞 초음파 거리(5번 읽은 중앙값)도 같이 출력 → 센서가 살아 있는지 확인
    --view-check --pan 125,135,145 --tilt 10,20,30 처럼 쉼표로 여러 값을 주면 조합마다 찍고 점수 순으로 출력
    기준 파일 만들기 (PC 에서, 저장소 루트): python drive/drive_policy_1207_us.py --make-view-ref laps_us
      (lap_060 이후 바퀴만 씀. 만든 파일을 모델과 함께 로봇 model/ 에 올림)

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
    --pan 135       카메라 좌우 서보 각도 (기본: 모델 .json 의 수집 각도)
    --tilt 20       카메라 상하 서보 각도 (기본: 모델 .json 의 수집 각도)
    --us-log        초음파 입력이 없는 모델에서도 초음파를 읽어 기록 (초음파 모델은 항상 읽음)
    --replay 경로   녹화된 lap_*.npz 파일 또는 폴더에 모델을 돌려 사람 조작과 비교 (PC, 로봇 불필요).
                    경로 대신 val 을 주면 모델 .json 에 적힌 검증 바퀴(학습 때 안 본 바퀴)만
    --laps 3        바퀴 수 (0 = 랩 판정 없음)
    --end-sec 0.6   마지막 코너 뒤 전진 몇 초에 종료 부저 (기본: 속도 100 모델 0.6, 속도 200 모델 0.3)
    --no-fallback   코너를 하나 더 돌았을 때의 늦은 부저 끄기 (그때는 부저 없이 정지)
    --no-beep       부저 안 울림 (판단·기록은 그대로)
    --corner-min-sec 0.25 / --corner-gap-sec 0.3   코너 세기 기준 (실물 기록 보고 조정할 때만. 기본: 속도 200 모델은 0.35 / 0.07)
    --log           주행 기록을 runs/drive_날짜_시각_1207_us.npz 로 저장 (충돌이면 ..._1207_us_crash.npz)
                    저장 항목
                      frames/actions/probs/times      스텝별 32x32 화면·행동·확률·출발 후 시각
                      model/hz/end_reason/crash/end_time
                      stack, frame_offsets            모델 입력 프레임 수, 넣은 프레임이 몇 스텝 전인지
                      pan/tilt                        주행 때 쓴 카메라 서보 각도
                      us_raw/us_mm/us_ms              스텝별 초음파 원시값 [mm, 실패 -1]·걸러진 값 [mm]·읽기 시간 [ms]
                      ultrasonic_offsets, us_used     모델에 넣은 초음파가 몇 스텝 전 값인지, 모델이 초음파를 쓰는지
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
    --show 파일     저장된 기록의 행동·코너·초음파·타이밍 요약만 출력 (drive_policy.py 로 만든 기록도 읽음).
                    지금 준 코너 기준(--corner-*)으로 다시 센 결과도 함께 출력 → 실물 기록으로 기준 조정
    --list          model/ 의 모델 목록
    --view-check    화면 확인 (위 설명)
    --beep-test     부저 시험 (바퀴 안 돎): 1) 부저만 2) 부저+바퀴 정지 명령 3) 초음파 읽는 중 4) 주행 때 방식(매 주기 다시 켜기).
                    각 단계가 들리는지, 끝난 뒤 조용해지는지 확인
    --make-view-ref 폴더   화면 확인 기준 파일 만들기 (PC, 학습에 쓴 lap_*.npz 폴더)
    --dry-run       로봇 없이 실행 (PC 테스트용, 모터·서보 없음, 초음파는 가짜 값)
    --fake-camera   카메라 대신 랜덤 이미지 (PC 테스트용)
"""
import argparse
import glob
import json
import math
import os
import re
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

# 카메라: 640x480 MJPG 30fps = 수집 노트북과 같은 모드 (1280x720 아님)
CAM_W, CAM_H, CAM_FPS, CAM_FOURCC = 640, 480, 30, "MJPG"
CAMERA_STALE_S = 0.5
WATCHDOG_TIMEOUT_S = 0.5
LOG_SUFFIX = "_1207_us"

DEFAULT_MODEL_DESC = "model/ 의 이미지+초음파 모델"   # 기본 모델 = .json 에 ultrasonic_offsets 가 있는 .onnx 중 가장 최근 파일
FALLBACK_PAN, FALLBACK_TILT = 135, 20         # 모델 .json 에 수집 각도가 없을 때만 (새 데이터의 수집 각도)
MIN_LAP_INDEX = 60                            # 새 데이터는 lap_060 부터 (--make-view-ref, --replay 폴더에서 씀)
US_MEDIAN, US_CLIP_MM = 3, 1000.0             # 초음파 거르기 기본값 (모델 .json 의 ultrasonic_preprocess 가 우선)
US_REG_H, US_REG_L = 0x1b, 0x1a               # 초음파 거리 레지스터 (상위·하위 바이트, mm)
IDLE_MIN_TICKS = 10                           # 터미널이 아닐 때 출발 전에 기록에 넣을 주기 수
VIEW_REF = "model/view_ref_laps_us.npz"       # 화면 확인 기준 (학습 데이터 각 바퀴의 첫 화면)
VIEW_SETTLE_S = 2.0                           # 서보 이동·자동 노출이 자리잡을 때까지 기다리는 시간
VIEW_TYPICAL, VIEW_P90, VIEW_WARN = 0.25, 0.40, 0.47   # 학습 출발 화면끼리 최근접 차이: 중앙·90%·97%

# 랩 판정 (모두 초 단위, 위 설명 참고)
START_BEEP_S, END_BEEP_S = 0.3, 0.5           # 부저 길이 [s]
BEEP_OFF_REPEAT = 6                           # 부저가 끝난 뒤 '끄기'를 다시 보내는 주기 수
BEEP_HOLD_STEP_S = 0.03                       # 종료 부저를 울리는 동안 '켜기'를 다시 보내는 간격 [s]
CORNERS_PER_LAP = 4
DEFAULT_LAPS = 3
DEFAULT_END_S = 0.6                           # 마지막 코너 뒤 전진 누적 [s] (근거는 맨 위 설명)
CORNER_MIN_S = 0.25                           # 순 좌회전이 이만큼 되면 코너 1개
CORNER_RESET_S = 0.15                         # 직진이 이만큼 이어지면 순 좌회전 0
CORNER_GAP_S = 0.30                           # 좌회전 아닌 행동이 이만큼 이어지면 코너 끝
CORNER_GAP_SHORT_S = 0.50                     # 짧게 돈 코너는 이만큼 기다려 이어지는 좌회전을 합침
CORNER_NET_FLOOR_S = 0.20                     # 오른쪽 보정으로 순 좌회전이 내려갈 수 있는 한도

# 빠른 속도(전진 200)로 모은 데이터로 학습한 모델용 기준. 직선이 짧아서(전진 0.2~0.5초) 위 기준(코너 끝 0.30초)이면
# 이어진 코너를 하나로 합쳐 덜 셈 → 종료 부저가 늦거나 안 울림.
# 근거: laps_us 의 spd200 64바퀴 (정지 뺀 사람 조작, 같은 화면에 모델을 돌린 판단)에서 파일별 코너 수가
#       0.25 / 0.30 → 44~55% 만 일치 (나머지는 덜 셈),  0.35 / 0.07 → 91~94% 일치, 모델 판단 기준 더 셈 0%.
#       3개 파일씩 이어 붙인 12코너 안팎에서는 21번 중 15번 일치·6번 덜 셈(대부분 1개)·더 셈 0번.  ※ 실물로는 미확인
FAST_SPEED = 150                              # 모델 수집 전진 속도(speed_forward)가 이 값 이상이면 아래 기준
CORNER_MIN_S_FAST = 0.35
CORNER_GAP_S_FAST = 0.07
END_S_FAST = 0.30                             # 속도 100 의 0.6초와 같은 거리 (0.6 × 100 / 200)


def lap_settings(args, speed_forward):
    """코너 세기 기준과 종료 전진 시간: 명령줄 값이 있으면 그것, 없으면 모델 수집 속도에 맞는 기본값.
    -> (CornerCounter 인자 dict, end_s, 빠른 속도 기준인지)"""
    fast = (speed_forward or 0) >= FAST_SPEED
    d_min, d_gap, d_end = ((CORNER_MIN_S_FAST, CORNER_GAP_S_FAST, END_S_FAST) if fast
                           else (CORNER_MIN_S, CORNER_GAP_S, DEFAULT_END_S))
    mn = args.corner_min_sec if args.corner_min_sec is not None else d_min
    gp = args.corner_gap_sec if args.corner_gap_sec is not None else d_gap
    end_s = args.end_sec if args.end_sec is not None else d_end
    return dict(min_s=mn, gap_s=gp, gap_short_s=max(CORNER_GAP_SHORT_S, gp)), end_s, fast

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


def us_models():
    """model/ 의 .onnx 중 같은 이름 .json 에 ultrasonic_offsets 가 있는 (이미지+초음파) 모델들. 오래된 → 최근 순"""
    out = []
    for p in glob.glob(os.path.join(PROJECT_ROOT, "model", "*.onnx")):
        try:
            with open(os.path.splitext(p)[0] + ".json", encoding="utf-8") as f:
                if json.load(f).get("ultrasonic_offsets") is not None:
                    out.append(p)
        except (OSError, ValueError):
            pass
    return sorted(out, key=os.path.getmtime)


def default_model():
    models = us_models()
    return models[-1] if models else None


def lap_index(path):
    m = re.match(r"lap_(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


# ===================== 초음파 거르기 · 모델 입력 만들기 =====================
class UltrasonicFilter:
    """notebooks/W10_train_us_fusion.py 의 UltrasonicFilter 와 같아야 함 (학습 = 주행).
    제어 주기마다 step(raw_mm) 한 번. raw_mm 이 음수 또는 None (읽기 실패) 이면 직전 정상값 (아직 없으면 clip).
    반환 = 최근 median 개 중앙값을 0~clip 으로 자르고 clip 으로 나눈 값 (0~1)"""

    def __init__(self, median=US_MEDIAN, clip_mm=US_CLIP_MM):
        self.buf = deque(maxlen=median)
        self.clip = float(clip_mm)
        self.last_valid = None

    def step(self, raw_mm):
        if raw_mm is None or raw_mm < 0:
            v = self.last_valid if self.last_valid is not None else self.clip
        else:
            v = float(raw_mm)
            self.last_valid = v
        self.buf.append(v)
        m = float(np.median(np.asarray(self.buf)))
        return min(max(m, 0.0), self.clip) / self.clip


class InputBuilder:
    """화면·초음파 기록 → 모델 입력. 주행 루프와 --replay 가 같은 코드를 씀.
    push() 를 제어 주기마다 한 번 (출발 전 서 있는 동안에도), 출발 직전에 pad() 한 번, 그 뒤 스텝마다 push() → inputs()"""

    def __init__(self, f_offsets, u_offsets=None, us_filter=None):
        self.f_offsets, self.u_offsets, self.flt = f_offsets, u_offsets, us_filter
        self.window = max(list(f_offsets) + list(u_offsets or [0])) + 1    # 들고 있을 스텝 수 (가장 먼 것까지)
        self.frames, self.us = deque(maxlen=self.window), deque(maxlen=self.window)

    def push(self, small_chw, us_raw_mm=None):
        self.frames.append(small_chw)
        if self.flt is not None:
            self.us.append(self.flt.step(us_raw_mm))

    def pad(self):
        """기록이 모자라면 가장 오래된(서 있는) 값으로 앞을 채움 → 첫 스텝부터 모든 오프셋이 채워짐"""
        for q in (self.frames, self.us):
            while 0 < len(q) < self.window - 1:
                q.appendleft(q[0])

    @property
    def us_mm(self):
        """가장 최근의 걸러진 거리 [mm] (초음파를 안 읽으면 nan)"""
        return self.us[-1] * self.flt.clip if self.us else float("nan")

    def inputs(self):
        """-> (image (1, 장수*3, 32, 32) float32 [0,1], ultrasonic (1, 개수) float32 [0,1] 또는 None)"""
        n = len(self.frames)
        x = np.stack([self.frames[max(-1 - o, -n)] for o in self.f_offsets])
        x = x.astype(np.float32).reshape(1, -1, 32, 32) / 255.0
        u = None
        if self.u_offsets is not None:
            k = len(self.us)
            u = np.array([[self.us[max(-1 - o, -k)] for o in self.u_offsets]], np.float32)
        return x, u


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
    all_files = sorted(glob.glob(os.path.join(lap_dir, "lap_*.npz")))
    files = [f for f in all_files if lap_index(f) >= MIN_LAP_INDEX]
    if len(files) < len(all_files):
        print(f"번호가 {MIN_LAP_INDEX} 보다 작은 옛 데이터 {len(all_files) - len(files)}개는 뺌")
    if not files:
        raise SystemExit(f"{lap_dir} 에 lap_{MIN_LAP_INDEX:03d} 이후의 lap_*.npz 가 없습니다")
    firsts, names, cfgs = [], [], []
    for f in files:
        with np.load(f, allow_pickle=True) as d:
            firsts.append(d["frames"][0])
            names.append(os.path.basename(f))
            c = json.loads(str(d["config"]))
            cfgs.append((c.get("control_hz"), c.get("camera_pan"), c.get("camera_tilt")))
    main_cfg = max(set(cfgs), key=cfgs.count)           # 가장 많은 바퀴가 쓴 수집 설정
    if len(set(cfgs)) > 1:
        print(f"[경고] 수집 설정 (Hz, pan, tilt) 이 섞여 있음 → 가장 많은 {main_cfg} 만 쓰고 "
              f"{len(cfgs) - cfgs.count(main_cfg)}개는 뺌")
        firsts = [x for x, c in zip(firsts, cfgs) if c == main_cfg]
        names = [x for x, c in zip(names, cfgs) if c == main_cfg]
    firsts = np.array(firsts, np.uint8)
    nn = _nearest_dist(_norm_gray(firsts)) if len(firsts) > 1 else np.zeros(0)
    out = os.path.join(PROJECT_ROOT, VIEW_REF)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    np.savez_compressed(out, frames=firsts, names=np.array(names), nn=nn,
                        collect=np.array(json.dumps([main_cfg])))
    print(f"저장: {out}  ({len(firsts)}바퀴의 첫 화면, 수집 설정 (Hz, pan, tilt) = {main_cfg})")
    if len(nn):
        print(f"출발 화면끼리 최근접 차이: 중앙 {np.median(nn):.3f}, 90% {np.percentile(nn, 90):.3f}, "
              f"97% {np.percentile(nn, 97):.3f}")
    else:
        print("바퀴가 1개뿐이라 판정 기준은 기본값을 씁니다 (바퀴가 모이면 다시 만들 것)")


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
            if "nn" in r.files and len(r["nn"]) > 1:
                typ, p90, warn = (float(v) for v in np.percentile(r["nn"], [50, 90, 97]))
        g_ref = _norm_gray(ref_frames)
        print(f"기준: {VIEW_REF} ({len(ref_frames)}장). 학습 출발 화면끼리 차이 = 보통 {typ:.2f}, 90% {p90:.2f} 이하")
    else:
        print(f"[알림] 기준 파일 {VIEW_REF} 가 없어 점수 없이 사진만 저장합니다 (PC 에서 --make-view-ref laps_us 로 만들어 함께 올리기)")
    print("로봇을 수집 때처럼 출발선에 놓았는지 확인하세요. 바퀴는 돌지 않습니다.\n")
    robot, cam, results = None, None, []
    try:
        robot = Robot(args.dry_run, move=False)
        robot.us_switch(True)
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
                us_mm = robot.read_us_median()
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
                      + (f"차이 {score:.3f}  {verdict}  " if score is not None else "")
                      + (f"앞 초음파 {us_mm}mm  " if us_mm >= 0 else "앞 초음파 읽기 실패  ") + path)
    except (KeyboardInterrupt, SystemExit) as e:
        print(f"\n중단 ({type(e).__name__})")
    finally:
        if robot is not None:
            robot.stop()
            robot.us_switch(False)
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
    """PC 시험용 가짜 로봇: 모터·서보는 아무것도 안 함. 초음파는 300~800mm 를 천천히 오가고 13번에 한 번 읽기 실패"""

    def __init__(self):
        self._us_calls, self._us_val = 0, 0

    def Ctrl_Muto(self, i, s): pass
    def Ctrl_Servo(self, i, a): pass

    def Ctrl_BEEP_Switch(self, s):
        print(f"\n[FakeBot] 부저 {'ON' if s else 'OFF'}", flush=True)

    def Ctrl_Ulatist_Switch(self, s):
        print(f"[FakeBot] 초음파 {'ON' if s else 'OFF'}", flush=True)

    def read_data_array(self, reg, n):
        if reg == US_REG_H:
            self._us_calls += 1
            if self._us_calls % 13 == 0:
                return None                             # 실제 라이브러리도 I2C 오류면 None 을 돌려줌
            self._us_val = int(round((550 + 250 * math.sin(self._us_calls / 20.0)) / 17.0)) * 17
            return [self._us_val >> 8]
        return [self._us_val & 0xFF]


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

    def us_switch(self, on):
        try:
            with self.lock:
                self.bot.Ctrl_Ulatist_Switch(1 if on else 0)
        except Exception as e:
            print("초음파 스위치 명령 실패:", e)

    def read_us(self):
        """차체 앞 초음파 거리 [mm]. 읽기 실패는 -1 (수집 노트북과 같은 방식·같은 값)"""
        try:
            with self.lock:
                hi = self.bot.read_data_array(US_REG_H, 1)[0]
                lo = self.bot.read_data_array(US_REG_L, 1)[0]
            return (int(hi) << 8) | int(lo)
        except Exception:
            return -1

    def read_us_median(self, n=5, gap=0.05):
        """n 번 읽어 성공한 값의 중앙값 [mm] (모두 실패면 -1). 화면 확인용"""
        vals = []
        for _ in range(n):
            v = self.read_us()
            if v >= 0:
                vals.append(v)
            time.sleep(gap)
        return int(np.median(vals)) if vals else -1


class Buzzer:
    """부저를 '한 번 켜고 한 번 끄는 명령'이 아니라 '상태'로 다룸.
    울려야 하는 동안에는 제어 주기마다 '켜기'를 다시 보내고, 끝나면 '끄기'를 여러 번 보냄.
    (켜기·끄기를 한 번씩만 보내면 보드가 그 한 번을 놓쳤을 때 안 울리거나 끝없이 울림 — 12-07 실물 증상.
     시작 부저가 좌회전 출발 때 안 들리고, 가끔 부저가 안 꺼지는 문제)
    타이머 스레드를 쓰지 않고 주 스레드(제어 루프)에서만 보드에 명령을 보냄"""

    def __init__(self, robot):
        self.robot = robot
        self.until = 0.0                   # 이 시각(time.monotonic)까지 울림
        self.off_left = 0                  # 남은 '끄기' 재전송 횟수
        self.on_sent = self.off_sent = 0   # 보낸 명령 수 (기록·확인용)

    def _send(self, on):
        self.robot.beep(on)
        if on:
            self.on_sent += 1
        else:
            self.off_sent += 1

    def start(self, duration):
        """지금부터 duration 초 울림. 바로 '켜기'를 보내고, 이후 service() 가 주기마다 다시 보냄"""
        self.until = time.monotonic() + duration
        self.off_left = BEEP_OFF_REPEAT
        self._send(True)

    def service(self):
        """제어 주기마다 모터 명령 '뒤에' 한 번 호출: 울릴 시간이면 '켜기', 끝난 직후 몇 주기는 '끄기'"""
        if time.monotonic() < self.until:
            self._send(True)
        elif self.off_left > 0:
            self.off_left -= 1
            self._send(False)

    def hold(self, tick=None):
        """제어 루프가 끝난 뒤(종료 부저): 울릴 시각까지 '켜기'를 다시 보내며 기다린 다음 끔.
        tick = 그동안 주기적으로 부를 함수 (워치독 하트비트)"""
        while time.monotonic() < self.until:
            self._send(True)
            if tick is not None:
                tick()
            time.sleep(BEEP_HOLD_STEP_S)
        self.off()

    def off(self, repeat=3):
        """부저 끄기 ('끄기'를 조금씩 띄워 여러 번). 끝날 때 보드에 보내는 마지막 명령이 되게 부를 것"""
        self.until, self.off_left = 0.0, 0
        for i in range(repeat):
            self._send(False)
            if i + 1 < repeat:
                time.sleep(0.02)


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
US_KEYS = ["us_raw", "us_mm", "us_ms"]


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
    if "us_ms" in d and len(d["us_ms"]):
        row("초음파 읽기 시간", d["us_ms"], scale=1.0, note="   (I2C 2바이트)")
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


def us_summary(us_raw, us_mm, used):
    ur, um = np.asarray(us_raw), np.asarray(us_mm, float)
    ok = ur[ur >= 0]
    out = f"초음파 ({'모델 입력' if used else '기록만'}): 읽기 {len(ur)}회 중 실패 {int((ur < 0).sum())}회"
    if len(ok):
        out += f", 원시값 중앙 {np.median(ok):.0f}mm (최소 {ok.min()} ~ 최대 {ok.max()})"
    if np.isfinite(um).any():
        out += f", 걸러진 값 최소 {np.nanmin(um):.0f}mm"
    return out


def _corner_lines(times, corners):
    cs = np.where(np.diff(np.r_[0, corners]) > 0)[0]
    out = "  코너 확정 시각: " + (", ".join(f"{float(times[i]):.1f}" for i in cs) or "없음")
    ls = [i for i in cs if int(corners[i]) % CORNERS_PER_LAP == 0]
    if ls:
        out += "\n  바퀴 완료(4번째 코너) 시각: " + ", ".join(f"{float(times[i]):.1f}" for i in ls)
    return out


def show_log(path, laps=DEFAULT_LAPS, args=None):
    with np.load(path) as rec:
        d = {k: rec[k] for k in rec.files if k != "frames"}
    # 다시 셀 때의 기준: 명령줄 값 > 기록에 남은 주행 때 값 > 기본값
    rec_kw = json.loads(str(d["corner_params"])) if "corner_params" in d else {}
    mn = args.corner_min_sec if args is not None and args.corner_min_sec is not None else rec_kw.get("min_s", CORNER_MIN_S)
    gp = args.corner_gap_sec if args is not None and args.corner_gap_sec is not None else rec_kw.get("gap_s", CORNER_GAP_S)
    end_s = (args.end_sec if args is not None and args.end_sec is not None
             else float(d["end_sec"]) if "end_sec" in d else DEFAULT_END_S)
    corner_kw = dict(min_s=mn, gap_s=gp, gap_short_s=max(CORNER_GAP_SHORT_S, gp))
    a = d["actions"]
    hz = float(d["hz"]) if "hz" in d else 7.0
    print(f"{path}: {len(a)}스텝, {float(d['times'][-1]):.1f}s, 모델 {d.get('model')}, "
          f"종료 이유 {d.get('end_reason', '-')}")
    if "pan" in d:
        print(f"  카메라 pan {int(d['pan'])} / tilt {int(d['tilt'])}")
    print("행동 횟수: " + ", ".join(f"{NAMES[i]} {int(np.sum(a == i))}" for i in range(4)))
    if "us_raw" in d and len(d["us_raw"]):
        print(us_summary(d["us_raw"], d["us_mm"], bool(d.get("us_used", False))))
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


def warn_default_app():
    """Yahboom 기본 앱(raspbot.pyc)이 떠 있으면 알림. 같은 보드(모터·부저·초음파)와 카메라를 쓰는 프로그램이라
    주행 전에 꺼 두는 것이 맞음 (부팅하면 자동으로 다시 뜸)"""
    try:
        pids = subprocess.run(["pgrep", "-f", "project_demo/raspbot/raspbot.pyc"], capture_output=True, text=True,
                              timeout=2).stdout.split()
    except Exception:
        return
    if pids:
        print(f"[경고] Yahboom 기본 앱(raspbot.pyc, pid {', '.join(pids)})이 실행 중입니다. 같은 보드를 쓰는 프로그램이니 "
              "먼저 끄세요:  sh /home/pi/project_demo/raspbot/killprocess.sh")


def beep_test(args):
    """부저 시험. 바퀴는 돌지 않음 (보내는 모터 명령은 속도 0 뿐). 단계마다 소리가 나는지, 끝난 뒤 조용해지는지 귀로 확인.
    어떤 조건에서 부저가 안 울리거나 안 꺼지는지 가려내는 용도"""
    if not args.dry_run:
        warn_default_app()
    robot = Robot(args.dry_run, move=False, beep=True)
    bz = Buzzer(robot)

    def run(label, each_step, reassert, seconds=0.5):
        print(f"\n{label}", flush=True)
        time.sleep(1.0)
        robot.beep(True)                                # '켜기'는 처음 한 번
        t_end = time.monotonic() + seconds
        while time.monotonic() < t_end:
            each_step()
            if reassert:
                robot.beep(True)
            time.sleep(1.0 / 30)
        bz.off()
        print("   → 끝 (지금은 조용해야 함)", flush=True)
        time.sleep(1.0)

    try:
        run("1) 부저만 0.5초 (다른 명령 없음)", lambda: None, False)
        run("2) 부저를 켠 뒤 바퀴 정지 명령(속도 0)을 30Hz 로 0.5초", lambda: robot.set_wheels(0, 0), False)
        robot.us_switch(True)
        time.sleep(0.3)
        run("3) 초음파를 켜고 30Hz 로 읽으면서 0.5초", robot.read_us, False)
        run("4) 초음파 읽기 + 바퀴 정지 명령 + 매 주기 '켜기' 다시 보내기 (주행 때 방식) 0.5초",
            lambda: (robot.read_us(), robot.set_wheels(0, 0)), True)
    except (KeyboardInterrupt, SystemExit):
        print("\n중단")
    finally:
        robot.stop()
        robot.us_switch(False)
        bz.off()
    print("\n1~4 중 소리가 안 난 것, 끝난 뒤에도 계속 울린 것이 있으면 번호를 알려 주세요.")


def list_models():
    files = sorted(glob.glob(os.path.join(PROJECT_ROOT, "model", "*.onnx")) + glob.glob("*.onnx"))
    print(f"모델을 안 적으면 {DEFAULT_MODEL_DESC} 중 가장 최근 것({default_model()})을 씁니다. "
          "다른 모델 예: python3 drive/drive_policy_1207_us.py model/모델.onnx --no-move\n"
          "※ 이 스크립트는 카메라를 640x480 으로 엽니다 (수집 노트북과 같은 모드)\n")
    for p in files:
        cfg = os.path.splitext(p)[0] + ".json"
        if os.path.exists(cfg):
            with open(cfg, encoding="utf-8") as f:
                c = json.load(f)
            fo, uo = c.get("frame_offsets"), c.get("ultrasonic_offsets")
            print(f"  {p:<36} {c.get('control_hz')}Hz  "
                  + (f"{len(fo)}장 (최대 {max(fo)}스텝 전)" if fo else f"연속 {c.get('stack')}장")
                  + (f" + 초음파 {len(uo)}개" if uo else "")
                  + f"  best epoch {c.get('best_epoch')}  val 균형정확도 {c.get('val_balanced_acc')}%")
        else:
            print(f"  {p:<36} (설정 .json 없음 — 사용 불가)")


# ===================== 모델 =====================
def _check_offsets(offs, name):
    offs = [int(o) for o in offs]
    if not offs or min(offs) < 0 or offs != sorted(offs, reverse=True) or offs[-1] != 0:
        raise ValueError(f"{name} 는 오래된→최신 순서의 0 이상 정수이고 마지막이 0 이어야 합니다: {offs}")
    return offs


class Policy:
    """모델(.onnx + 같은 이름 .json)과 입력 구성. 주행 루프와 --replay 가 같이 씀.
    입력 1개(화면) 모델과 입력 2개(image, ultrasonic) 모델을 모두 받음"""

    def __init__(self, model_path, stack_arg=None):
        self.path = model_path
        with open(os.path.splitext(model_path)[0] + ".json", encoding="utf-8") as f:
            self.cfg = cfg = json.load(f)
        self.cc = cfg.get("collect_config", {})
        self.hz = cfg.get("control_hz") or self.cc.get("control_hz") or 10
        self.drop_stop = cfg.get("train_preprocess", {}).get("DROP_STOP", False)
        self.allowed = [a for a in (FWD, RIGHT, LEFT, STOP) if not (self.drop_stop and a == STOP)]
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        ins = self.sess.get_inputs()
        if len(ins) == 1:
            img, us = ins[0], None
        elif len(ins) == 2:
            us = next((i for i in ins if i.name == "ultrasonic"), None)
            if us is None:
                us = next((i for i in ins if len(i.shape) == 2), None)
            img = next((i for i in ins if i is not us), None)
            if us is None or img is None:
                raise ValueError(f"ONNX 입력 2개 중 초음파 입력을 알 수 없습니다: {[(i.name, i.shape) for i in ins]}")
        else:
            raise ValueError(f"ONNX 입력이 {len(ins)}개입니다 (1개 또는 2개만 지원): {[i.name for i in ins]}")
        if len(img.shape) != 4:
            raise ValueError(f"ONNX 화면 입력은 (N, 장수*3, 32, 32)여야 합니다: {img.shape}")
        channels = img.shape[1]
        offs = cfg.get("frame_offsets")
        if offs is not None:                                # 간격 두고 쌓기 모델
            if stack_arg is not None:
                raise ValueError("이 모델은 .json 의 frame_offsets 로 프레임을 고릅니다. --stack 은 쓸 수 없습니다")
            self.f_offsets = _check_offsets(offs, "frame_offsets")
        else:                                               # 예전 모델: 연속 stack장
            stack = stack_arg if stack_arg is not None else cfg.get("stack")
            if stack is None:
                stack = channels // 3 if isinstance(channels, int) and channels > 0 and channels % 3 == 0 else 5
            if isinstance(stack, bool) or not isinstance(stack, int) or stack < 1:
                raise ValueError("stack은 1 이상의 정수여야 합니다")
            self.f_offsets = list(range(stack - 1, -1, -1))
        n = len(self.f_offsets)
        if isinstance(channels, int) and channels != n * 3:
            raise ValueError(f"화면 {n}장은 {n * 3}채널이지만 ONNX 화면 입력은 {channels}채널입니다. 모델과 맞추세요")
        self.img_name = img.name
        self.us_name = us.name if us is not None else None
        up = cfg.get("ultrasonic_preprocess", {})
        self.us_median = int(up.get("median", US_MEDIAN))
        self.us_clip = float(up.get("clip_mm", US_CLIP_MM))
        self.u_offsets = None
        if us is not None:
            if cfg.get("ultrasonic_offsets") is None:
                raise ValueError("ONNX 에 초음파 입력이 있는데 .json 에 ultrasonic_offsets 가 없습니다")
            self.u_offsets = _check_offsets(cfg["ultrasonic_offsets"], "ultrasonic_offsets")
            k = us.shape[1] if len(us.shape) == 2 else None
            if isinstance(k, int) and k != len(self.u_offsets):
                raise ValueError(f"ultrasonic_offsets 는 {len(self.u_offsets)}개인데 ONNX 초음파 입력은 {k}개입니다")
        self.window = max(self.f_offsets + (self.u_offsets or [0])) + 1

    @property
    def uses_us(self):
        return self.us_name is not None

    def make_builder(self, read_us):
        flt = UltrasonicFilter(self.us_median, self.us_clip) if (read_us or self.uses_us) else None
        return InputBuilder(self.f_offsets, self.u_offsets, flt)

    def infer(self, x, u):
        """-> (행동, 확률 4개)"""
        feed = {self.img_name: x}
        if self.us_name is not None:
            feed[self.us_name] = u
        logits = self.sess.run(None, feed)[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        return max(self.allowed, key=lambda a: logits[a]), p

    def describe(self):
        out = (f"입력: 화면 {len(self.f_offsets)}장 = {self.f_offsets} 스텝 전 "
               f"(가장 먼 장 {max(self.f_offsets) / self.hz:.2f}초 전)")
        if self.uses_us:
            out += (f"\n      초음파 {len(self.u_offsets)}개 = {self.u_offsets} 스텝 전 "
                    f"(거르기: 실패→직전값, 최근 {self.us_median}개 중앙값, 0~{self.us_clip:.0f}mm, /{self.us_clip:.0f})")
        else:
            out += "\n      초음파 입력 없음 (화면만 쓰는 모델)"
        return out + f"\n      기록 {self.window}스텝 보관"


# ===================== 녹화된 바퀴 재생 (PC) =====================
def _runs(a):
    """행동 배열 -> 'F24 L18 ...' (같은 행동이 이어진 길이)"""
    out, st = [], 0
    for i in range(1, len(a) + 1):
        if i == len(a) or a[i] != a[st]:
            out.append("FRLS"[int(a[st])] + str(i - st))
            st = i
    return " ".join(out)


def replay(pol, path, corner_kw):
    """녹화된 바퀴를 주행 루프와 같은 InputBuilder 에 한 스텝씩 넣어 모델 판단을 사람 조작과 비교 (로봇 불필요).
    학습과 같은 시간축: 출발 전 서 있는 프레임은 Enter 전 기록으로 넣고, 중간 정지(S) 프레임은 지움 (자율주행은 멈추지 않으므로)"""
    if path == "val":                                       # 모델 .json 에 적힌 검증 바퀴 (학습 때 보지 않은 바퀴)
        names = pol.cfg.get("split", {}).get("val_laps") or []
        files = [n if os.path.isabs(n) else os.path.join(PROJECT_ROOT, n) for n in names]
        missing = [f for f in files if not os.path.isfile(f)]
        files = [f for f in files if os.path.isfile(f)]
        if not files:
            raise SystemExit("모델 .json 에 검증 바퀴 목록(split.val_laps)이 없거나, 그 파일들을 찾지 못했습니다")
        print(f"모델이 학습 때 보지 않은 검증 바퀴 {len(files)}개" + (f" (파일 없음 {len(missing)}개)" if missing else ""))
    else:
        if not os.path.exists(path):
            path = os.path.join(PROJECT_ROOT, path)
        if os.path.isdir(path):
            all_files = sorted(glob.glob(os.path.join(path, "lap_*.npz")))
            files = [f for f in all_files if lap_index(f) >= MIN_LAP_INDEX]
            if len(files) < len(all_files):
                print(f"번호가 {MIN_LAP_INDEX} 보다 작은 옛 데이터 {len(all_files) - len(files)}개는 뺌")
        else:
            files = [path] if os.path.isfile(path) else []
        if not files:
            raise SystemExit(f"{path} 에서 lap_*.npz 를 찾지 못했습니다")
    print(f"[replay] 모델 {pol.path}  ({pol.hz}Hz, val 균형정확도 {pol.cfg.get('val_balanced_acc')}%)")
    print(pol.describe())
    print("※ 사람이 조종한 화면에 모델을 돌린 것(오프라인)이라 실제 주행 결과와는 다릅니다. "
          "입력 만들기와 모델이 제대로 물리는지 보는 용도\n")
    want = {k: pol.cc.get(k) for k in ("control_hz", "camera_pan", "camera_tilt")}
    conf = np.zeros((4, 4), np.int64)
    n_steps, infer_ms = 0, []
    for f in files:
        name = os.path.basename(f)
        with np.load(f) as lap:
            frames, actions = lap["frames"], lap["actions"].astype(np.int64)
            cfg = json.loads(str(lap["config"])) if "config" in lap.files else {}
            us = lap["ultrasonic"].astype(np.int64) if "ultrasonic" in lap.files else None
        if pol.uses_us and us is None:
            print(f"  {name}: 'ultrasonic' 키가 없어 건너뜀 (초음파를 쓰는 모델)")
            continue
        moving = np.flatnonzero(actions != STOP)
        if not len(moving):
            print(f"  {name}: 움직인 기록이 없어 건너뜀")
            continue
        diff = {k: cfg.get(k) for k, v in want.items() if v is not None and cfg.get(k) != v}
        keep = np.zeros(len(actions), bool)
        keep[:moving[0]] = True                            # 출발 전 서 있는 프레임
        keep[moving] = True                                # 움직인 프레임만 이어 붙임
        fr, act = frames[keep], actions[keep]
        usr = us[keep] if us is not None else None
        start = int(moving[0])
        builder = pol.make_builder(False)
        for i in range(start):                             # Enter 전: 서 있는 동안의 기록
            builder.push(fr[i], int(usr[i]) if usr is not None else None)
        builder.pad()
        pred = []
        for i in range(start, len(act)):
            builder.push(fr[i], int(usr[i]) if usr is not None else None)
            x, u = builder.inputs()
            t_i = time.perf_counter()
            a_m, _ = pol.infer(x, u)
            infer_ms.append((time.perf_counter() - t_i) * 1000)
            pred.append(a_m)
        human, pred = act[start:], np.array(pred, np.int64)
        np.add.at(conf, (human, pred), 1)
        n_steps += len(pred)
        cc_h, cc_m = CornerCounter(1.0 / pol.hz, **corner_kw), CornerCounter(1.0 / pol.hz, **corner_kw)
        for a_h, a_m in zip(human, pred):
            cc_h.update(int(a_h))
            cc_m.update(int(a_m))
        rc = [f"{NAMES[k]} {100 * np.mean(pred[human == k] == k):.0f}" for k in (FWD, RIGHT, LEFT) if (human == k).any()]
        print(f"  {name}: {len(pred)}스텝  일치 {100 * np.mean(pred == human):5.1f}%  재현율 {' / '.join(rc)}  "
              f"코너 사람 {cc_h.count} · 모델 {cc_m.count}"
              + (f"  [수집 설정이 모델과 다름 {diff}]" if diff else ""))
        if len(files) == 1:
            print("    사람:", _runs(human))
            print("    모델:", _runs(pred))
    if n_steps:
        rc = [f"{NAMES[k]} {100 * conf[k, k] / conf[k].sum():.1f}% ({conf[k].sum()}개)"
              for k in (FWD, RIGHT, LEFT) if conf[k].sum()]
        print(f"\n합계: {n_steps}스텝, 일치 {100 * np.trace(conf) / conf.sum():.1f}%, 재현율 {' / '.join(rc)}, "
              f"추론 시간 중앙 {np.median(infer_ms):.2f}ms (이 PC 기준)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?")
    ap.add_argument("--no-move", action="store_true")
    ap.add_argument("--max-sec", type=float, default=60.0)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--stack", type=int, help="입력 프레임 수 (frame_offsets 가 없는 예전 모델만). JSON의 stack보다 우선")
    ap.add_argument("--log", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--fake-camera", action="store_true")
    ap.add_argument("--camera-buffers", type=int, choices=(0, 1, 2, 4), default=4,
                    help="카메라 버퍼 수 비교: 0=기본값 유지, 기본 4")
    ap.add_argument("--no-watchdog", action="store_true")
    ap.add_argument("--show", metavar="RUN_NPZ", help="저장된 주행 기록의 행동·코너·초음파·타이밍 요약만 출력 (로봇 불필요)")
    ap.add_argument("--pan", help="카메라 좌우 서보 각도 (기본: 모델 .json 의 수집 각도). "
                    "--view-check 에서는 125,135,145 처럼 여러 개")
    ap.add_argument("--tilt", help="카메라 상하 서보 각도 (기본: 모델 .json 의 수집 각도). --view-check 에서는 여러 개")
    ap.add_argument("--us-log", action="store_true", help="초음파 입력이 없는 모델에서도 초음파를 읽어 기록")
    ap.add_argument("--replay", metavar="LAP",
                    help="녹화된 lap_*.npz 파일 또는 폴더에 모델을 돌려 사람 조작과 비교 (PC, 로봇 불필요). "
                         "val = 모델 .json 의 검증 바퀴만")
    ap.add_argument("--list", action="store_true", help="모델 목록")
    ap.add_argument("--view-check", action="store_true", help="화면·초음파 확인 (바퀴 안 돎)")
    ap.add_argument("--make-view-ref", metavar="LAP_DIR", help="화면 확인 기준 파일 만들기 (PC, 예: laps_us)")
    ap.add_argument("--beep-test", action="store_true",
                    help="부저 시험 4단계 (바퀴 안 돎). 어떤 조건에서 안 울리거나 안 꺼지는지 귀로 확인")
    ap.add_argument("--laps", type=int, default=DEFAULT_LAPS, help=f"바퀴 수 (기본 {DEFAULT_LAPS}, 0 = 랩 판정 없음)")
    ap.add_argument("--end-sec", type=float,
                    help=f"마지막 코너 뒤 전진 몇 초에 종료 부저 (기본: 모델 수집 속도에 따라 {DEFAULT_END_S} 또는 {END_S_FAST})")
    ap.add_argument("--no-fallback", action="store_true", help="코너를 하나 더 돌았을 때 늦은 부저 대신 부저 없이 정지")
    ap.add_argument("--no-beep", action="store_true", help="부저 안 울림 (판단·기록은 그대로)")
    ap.add_argument("--corner-min-sec", type=float,
                    help=f"순 좌회전이 이만큼 되면 코너 1개 (기본: 속도에 따라 {CORNER_MIN_S} 또는 {CORNER_MIN_S_FAST})")
    ap.add_argument("--corner-gap-sec", type=float,
                    help=f"좌회전 아닌 행동이 이만큼 이어지면 코너 끝 (기본: 속도에 따라 {CORNER_GAP_S} 또는 {CORNER_GAP_S_FAST})")
    args = ap.parse_args()
    if (args.laps < 0 or (args.end_sec is not None and args.end_sec < 0)
            or (args.corner_min_sec is not None and args.corner_min_sec <= 0)
            or (args.corner_gap_sec is not None and args.corner_gap_sec <= 0)):
        ap.error("--laps, --end-sec 는 0 이상, --corner-* 는 0 보다 커야 합니다")

    if args.show:
        if not os.path.exists(args.show):
            args.show = os.path.join(PROJECT_ROOT, args.show)
        show_log(args.show, laps=args.laps or DEFAULT_LAPS, args=args)
        return
    if args.list:
        list_models()
        return
    if args.make_view_ref:
        make_view_ref(args.make_view_ref)
        return
    if args.beep_test:
        beep_test(args)
        return

    # 모델 (화면 확인은 모델 없이도 됨: 각도 기본값만 모델 .json 에서 가져옴)
    model_path = args.model or default_model() or ""
    if not args.model and len(us_models()) > 1:      # 어느 모델을 골랐는지 알림 (속도가 다른 모델이 섞여 있을 수 있음)
        others = [os.path.basename(p) for p in us_models()[:-1]]
        print(f"[알림] 모델을 안 적어서 가장 최근 것 {os.path.basename(model_path)} 을 씁니다. "
              f"다른 모델: {', '.join(others)}  (쓰려면 model/이름.onnx 를 적기)")
    if model_path and not os.path.exists(model_path):
        model_path = os.path.join(PROJECT_ROOT, model_path)
    have_model = bool(model_path) and os.path.isfile(model_path)
    cc = {}
    if have_model:
        try:
            with open(os.path.splitext(model_path)[0] + ".json", encoding="utf-8") as f:
                cc = json.load(f).get("collect_config", {})
        except (OSError, ValueError):
            cc = {}

    def angles(text, default, hi, name):
        if text is None:
            return [int(default)]
        try:
            vals = [int(v) for v in str(text).split(",") if v.strip()]
        except ValueError:
            ap.error(f"--{name} 는 정수 (화면 확인은 쉼표로 여러 개)")
        if not vals or not all(0 <= v <= hi for v in vals):
            ap.error(f"--{name} 는 0~{hi}")
        return vals

    pans = angles(args.pan, cc.get("camera_pan", FALLBACK_PAN), 180, "pan")
    tilts = angles(args.tilt, cc.get("camera_tilt", FALLBACK_TILT), 110, "tilt")
    if args.view_check:
        view_check(args, pans, tilts)
        return
    if not have_model:
        print(f"모델 파일이 없습니다: {model_path or DEFAULT_MODEL_DESC}\n")
        list_models()
        return
    try:
        pol = Policy(model_path, args.stack)
    except (OSError, ValueError) as e:
        ap.error(str(e))
    # 코너 세기 기준·종료 전진 시간: 명령줄 값이 없으면 모델 수집 속도에 맞는 기본값
    corner_kw, end_s, fast = lap_settings(args, pol.cc.get("speed_forward"))
    if args.replay:
        replay(pol, args.replay, corner_kw)
        return
    if len(pans) != 1 or len(tilts) != 1:
        ap.error("주행할 때는 --pan / --tilt 에 값을 하나씩만 주세요")
    pan, tilt = pans[0], tilts[0]

    hz, cc = pol.hz, pol.cc
    sf, so, si = (cc.get("speed_forward", 60) * args.speed, cc.get("turn_outer", 60) * args.speed,
                  cc.get("turn_inner", 0) * args.speed)
    wheel = {FWD: (sf, sf), RIGHT: (so, si), LEFT: (si, so), STOP: (0, 0)}
    read_us = pol.uses_us or args.us_log

    print(f"모델 {pol.path}  ({hz}Hz, val 균형정확도 {pol.cfg.get('val_balanced_acc')}%)")
    print(pol.describe() + ("  | 초음파는 읽어서 기록만 (--us-log)" if read_us and not pol.uses_us else ""))
    jp, jt = cc.get("camera_pan"), cc.get("camera_tilt")
    print(f"카메라 pan {pan} / tilt {tilt}  "
          + ("(= 모델 수집 각도)" if (pan, tilt) == (jp, jt) else f"(모델 수집 각도 pan {jp} / tilt {jt} 와 다름)")
          + f",  {CAM_W}x{CAM_H} {CAM_FOURCC}")
    print(f"바퀴: 전진 {sf:.0f}, 회전 바깥 {so:.0f} / 안쪽 {si:.0f}"
          + ("  (정지는 학습 안 됨 → 선택지에서 제외)" if pol.drop_stop else ""))
    judge = LapJudge(hz, laps=args.laps, end_s=end_s, fallback=not args.no_fallback, **corner_kw)
    if args.laps:
        print(f"랩: {args.laps}바퀴 (코너 {judge.target}개), 종료 부저 = 코너 {judge.target}개 뒤 전진 {end_s:.2f}초"
              + ("" if args.no_fallback else f"  (못 울리면 {judge.target + 1}번째 코너에서 늦은 부저)")
              + ("  | 부저 꺼짐 (--no-beep)" if args.no_beep else ""))
        print(f"코너 기준: {judge.corners.params()}"
              + (f"  ← 전진 속도 {cc.get('speed_forward')} 모델용 기준 (spd200 수집 데이터로 정함, 실물 미확인)" if fast else ""))
    else:
        print("랩 판정 없음 (--laps 0): 코너만 세고 키·Ctrl+C·--max-sec 로 멈춤")
    if args.no_move:
        print("※ --no-move: 모터는 돌지 않고 판단만 출력합니다 (바퀴가 안 돌아 코너·부저 판정은 실제와 다름)")

    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), _raise_exit)

    robot, cam, keys, wd, buzzer = None, None, Keys(), None, None
    log = {"frames": [], "actions": [], "probs": [], "times": []}
    log.update({k: [] for k in TIMING_KEYS + LAP_KEYS + US_KEYS})
    t0, finish_time = None, -1.0
    end_reason = "error"                               # 정상 경로에서 덮어씀. 예외로 끝나면 error 로 남음
    period = 1.0 / hz
    builder = pol.make_builder(read_us)
    if not args.dry_run:
        warn_default_app()
    try:
        robot = Robot(args.dry_run, move=not args.no_move, beep=not args.no_beep)
        buzzer = Buzzer(robot)
        robot.set_camera(pan, tilt)
        if read_us:
            robot.us_switch(True)                      # 초음파 켜기 (끝날 때 finally 에서 끔)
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

        def heartbeat():
            if wd:
                wd.stdin.write(b"."); wd.stdin.flush()

        # 출발 전: 서 있는 동안 제어 주기마다 화면·초음파를 기록에 넣음 (Enter 순간 바로 출발)
        def observe_idle():
            builder.push(preprocess(cam.latest()[0]), robot.read_us() if read_us else None)

        if keys.ok:
            print("\n로봇을 시작선에 놓고 Enter 를 누르면 " + ("시작 부저와 함께 " if args.laps else "")
                  + "출발합니다 (다른 키 = 종료)")
            next_idle = time.monotonic()
            while True:
                k = keys.pressed(0.01)
                if wd:
                    wd.stdin.write(b"."); wd.stdin.flush()
                if time.monotonic() >= next_idle:
                    observe_idle()
                    next_idle += period
                if k and k in (b"\n", b"\r"):
                    break
                if k:
                    print("시작 전 종료")
                    end_reason = "key"
                    return
        else:
            for _ in range(IDLE_MIN_TICKS):
                observe_idle()
                time.sleep(period)
        builder.pad()                                   # 기록이 모자라면 가장 오래된(서 있는) 값으로 채움

        keys.flush()
        if args.laps:
            buzzer.start(START_BEEP_S)                  # 시작 부저 (Enter = 사람의 시작 지시). 이후 매 주기 다시 보냄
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
            # 1-1. 초음파 (수집 때와 같이 제어 주기마다 한 번)
            t_u = time.perf_counter()
            us_raw = robot.read_us() if read_us else -1
            us_ms = (time.perf_counter() - t_u) * 1000 if read_us else float("nan")
            # 2. build_state
            small = preprocess(frame)
            builder.push(small, us_raw if read_us else None)
            x, u = builder.inputs()
            # 3. inference
            t_i = time.perf_counter()
            action, p = pol.infer(x, u)
            infer_ms = (time.perf_counter() - t_i) * 1000
            # 3-1. 랩 판정 (코너 수·종료 부저)
            event, n_corner, n_lap, fwd_after = judge.update(action)
            # 4. do_action  (종료면 먼저 정지하고 바로 종료 부저)
            t_w = time.perf_counter()
            if event == "finish":
                robot.stop()
                buzzer.start(END_BEEP_S)               # 종료 부저: 정지 직후 바로 켬 (아래 hold 에서 끝까지 유지 후 끔)
                finish_time = time.monotonic() - t0
            elif event == "overrun":
                robot.stop()
            else:
                robot.set_wheels(*wheel[action])
            wheel_ms = (time.perf_counter() - t_w) * 1000
            last_cmd_t = time.monotonic()
            buzzer.service()                           # 모터 명령 '뒤에' 부저 상태를 다시 보냄 (켜기 유지 / 끄기 재전송)
            counts[action] += 1
            heartbeat()
            # 충돌 시에는 --log 가 없어도 저장하므로 항상 쌓아 둠 (32x32 라 60초에 약 1MB)
            log["frames"].append(small); log["actions"].append(action)
            log["probs"].append(p); log["times"].append(now - t0)
            for k, v in zip(TIMING_KEYS, (loop_dt, cmd_age, frame_age, last_cmd_t - t_frame,
                                          infer_ms, wheel_ms, cam_new, last_cmd_t - t0, dec_ms)):
                log[k].append(v)
            for k, v in zip(LAP_KEYS, (n_corner, n_lap, fwd_after)):
                log[k].append(v)
            for k, v in zip(US_KEYS, (us_raw, builder.us_mm, us_ms)):
                log[k].append(v)
            if event == "corner":
                print(f"\n  코너 {n_corner}" + (f"/{judge.target}" if judge.target else "") + f"  ({now - t0:.1f}s)"
                      + (f"  → {n_corner // CORNERS_PER_LAP}바퀴째 마지막 코너" if n_corner % CORNERS_PER_LAP == 0 else ""))
            print(f"\r{now - t0:6.1f}s  {NAMES[action]:<4}  "
                  f"전진 {p[FWD]:.2f}  우 {p[RIGHT]:.2f}  좌 {p[LEFT]:.2f}  "
                  + (f"| 초음파 {builder.us_mm:4.0f}mm " if read_us else "")
                  + (f"| 바퀴 {n_lap}/{args.laps} 코너 {n_corner}/{judge.target} 전진후 {max(fwd_after, 0):.2f}s "
                     if args.laps else f"| 코너 {n_corner} ")
                  + f"| 루프 {loop_dt * 1000:4.0f}ms 추론 {infer_ms:4.1f}ms 프레임 {frame_age * 1000:3.0f}ms "
                  f"카메라 {cam.recent_hz():4.1f}Hz | 주기 초과 {overrun}  ",
                  end="", flush=True)
            if event == "finish":
                print(f"\n\n종료 부저! {args.laps}바퀴 {finish_time:.2f}s  (이유: "
                      + ("마지막 코너 뒤 전진" if judge.finish_by == "steps" else "코너 하나 더 돎 → 늦은 부저") + ")")
                end_reason = "finish"
                buzzer.hold(heartbeat)                 # 종료 부저를 끝까지 울린 뒤 끔 (그동안 워치독 하트비트 유지)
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
            if read_us:
                robot.us_switch(False)
        if buzzer is not None:
            buzzer.off()                               # 모터 정지·초음파 끄기 '뒤에' 부저 끄기를 여러 번 (어떤 경로로 끝나든)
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
            if read_us:
                timing["us_ms"] = np.array(log["us_ms"], np.float64)
            print_timing(timing, hz)
            if read_us:
                print("\n" + us_summary(log["us_raw"], log["us_mm"], pol.uses_us))
            nc = log["corners"][-1]
            print(f"\n[랩] 코너 {nc}개 = {nc // CORNERS_PER_LAP}바퀴 + {nc % CORNERS_PER_LAP}코너 | 종료 부저 "
                  + (f"{finish_time:.2f}s ({judge.finish_by})" if finish_time > 0 else "없음"))
            if buzzer is not None:
                print(f"[부저] 보낸 명령: 켜기 {buzzer.on_sent}회 · 끄기 {buzzer.off_sent}회"
                      + ("  (--no-beep: 켜기는 보드에 보내지 않음)" if args.no_beep else ""))
        if (args.log or crash or end_reason in ("finish", "overrun")) and timing is not None:
            os.makedirs(RUN_DIR, exist_ok=True)
            tag = f"_{end_reason}" if end_reason in ("crash", "finish", "overrun") else ""
            path = os.path.join(RUN_DIR, time.strftime("drive_%Y%m%d_%H%M%S") + LOG_SUFFIX + tag + ".npz")
            np.savez_compressed(path, frames=np.array(log["frames"], np.uint8),
                                actions=np.array(log["actions"], np.int64), probs=np.array(log["probs"]),
                                times=np.array(log["times"]), model=np.array(pol.path),
                                end_reason=np.array(end_reason), crash=np.array(crash),
                                end_time=np.array(log["times"][-1]), hz=np.array(float(hz)),
                                stack=np.array(len(pol.f_offsets)), frame_offsets=np.array(pol.f_offsets, np.int64),
                                ultrasonic_offsets=np.array(pol.u_offsets or [], np.int64),
                                us_used=np.array(pol.uses_us), us_read=np.array(read_us),
                                beep_on_sent=np.array(buzzer.on_sent if buzzer is not None else 0),
                                beep_off_sent=np.array(buzzer.off_sent if buzzer is not None else 0),
                                us_raw=np.array(log["us_raw"], np.int64), us_mm=np.array(log["us_mm"], np.float64),
                                pan=np.array(pan), tilt=np.array(tilt),
                                laps=np.array(args.laps), end_sec=np.array(end_s),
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
