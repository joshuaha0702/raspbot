# coding: utf-8
"""
이미지 + 초음파 합치기 모델 학습 (TP1 새 데이터: 카메라 pan 135 · tilt 20 · 30Hz · 차체 앞 초음파)

데이터: 로봇 ~/Week9/laps 의 lap_060 부터 (그 앞 001~059 는 옛 설정). npz 키
    frames (N,3,32,32) uint8 RGB / actions (N,) 0 전진 1 우 2 좌 3 정지 / timestamps / config (JSON)
    ultrasonic (N,) int32 — 차체 앞 거리 [mm], 읽기 실패 -1
    → 노트북(PC)으로 받아 raspbot/laps_us/ 에 두고 실행 (폴더 이름은 --data 로 바꿀 수 있음)

같은 검증 바퀴·같은 시드로 5가지를 비교:
    image_only : LeNet (지금 모델과 같은 구조)          30채널 → 120 → 84 → 4
    us_only    : 초음파만                                10 → 32 → 32 → 4
    fuse_A     : LeNet 특징 120 + 초음파 10 그대로       130 → 84 → 4
    fuse_B     : 초음파 10 → 16 을 LeNet 특징과 합침     136 → 84 → 4
    fuse_C     : 초음파 10 → 32 → 16 을 합침             136 → 84 → 4
그리고 fuse_* 중 평균 점수가 가장 좋은 구성의 최고 시드를 로봇용 ONNX(입력 2개: image, ultrasonic)로 내보냄.

입력 (2초 기억, W10_train_span2s.py 와 같은 방식)
    이미지 10장 = FRAME_OFFSETS 스텝 전 화면 (기본 60,39,26,17,11,7,4,2,1,0 = 30Hz 에서 2초. 연속 10장은 list(range(9,-1,-1)))
    초음파 10개 = 같은 시점의 '걸러진' 거리
    시간축: 출발 전 서 있는 프레임은 남기고 중간 정지(S) 프레임은 지움 (자율주행은 멈추지 않으므로).
            이력이 모자라면 가장 오래된(출발 전 서 있는) 값으로 채움 = 주행 때 Enter 전 서 있는 화면으로 채우는 것과 같음
    초음파 거르기 (UltrasonicFilter, 주행 스크립트에서도 이 클래스를 그대로 써야 함 — 제어 주기마다 step 한 번)
            -1(실패) → 직전 정상값 (아직 없으면 1000mm) → 최근 3개 중앙값 → 0~1000mm 로 자르기 → /1000

학습
    Adam lr 3e-4, 80 에폭, 배치 64, 클래스 가중치 = 빈도 역수(상한 5), 정지 라벨 제외
    이미지 증강: 밝기·대비·노이즈·±2px.  좌우 반전은 안 함 (카메라가 왼쪽을 보고 늘 반시계로 돌아서 반전 화면은 실제로 안 생김)
    초음파 증강: σ 10mm 잡음, 값마다 5% 확률로 ±200mm 튐, 0~1 자르기
    초음파 빼고 학습: fuse_* 는 샘플의 20% 에서 초음파 갈래 출력을 0 으로 (초음파에만 기대지 않게)
    점수(val_bacc): 검증 바퀴의 행동별 재현율 평균 (전진·우·좌 중 검증 표본 BACC_MIN_COUNT 개 이상인 것만)
    초음파 의존도: 검증 때 초음파 입력을 샘플끼리 섞으면 점수가 얼마나 떨어지는지

실행 (저장소 루트에서)
    python notebooks/W10_train_us_fusion.py                          # fuse 3개 × 시드 1 학습 + 요약 + 내보내기
    python notebooks/W10_train_us_fusion.py --configs fuse_A,fuse_B  # 일부 구성만
    python notebooks/W10_train_us_fusion.py --export-only            # 저장된 결과에서 내보내기만
    python notebooks/W10_train_us_fusion.py --speed 200 --configs fuse_A --out analysis/us_fusion_spd200 --name spd200
                                                                     # 속도 200 으로 모은 바퀴만, 합치기 A 하나만
    옵션: --data 폴더1,폴더2  --epochs 80  --seeds 0,1,2  --out analysis/us_fusion  --model-dir model
          --export-config fuse_B  --no-export
          --speed 200   그 전진 속도로 모은 바퀴만 사용 (한 폴더에 속도가 섞여 있으면 꼭 줘야 함. 안 주면 멈춤)
          --name spd200 내보낼 모델 파일 이름 (model/spd200.onnx/.json, 같은 이름은 덮어씀)
          --tag spd200  --name 을 안 줄 때 이름에 넣을 꼬리표 (us_fuse_A_spd200_s0e17)
결과: <out>/results.json (체크포인트 .pt 는 .gitignore),
      <model-dir>/<--name 으로 준 이름>.onnx/.json  (안 주면 us_<구성>[_<꼬리표>]_s<시드>e<에폭>)
      지금 쓰는 모델: model/spd100 (전진 100 데이터, fuse_A 시드1 에폭72), model/spd200 (전진 200 데이터, fuse_A 시드0 에폭17)
"""
import argparse
import glob
import hashlib
import json
import os
import re
import tempfile
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ===================== 설정 =====================
DATA_DIRS = ["laps_us"]
MIN_LAP_INDEX = 60                                   # 이 번호부터가 새 데이터
REQUIRE = {"control_hz": 30, "camera_pan": 135, "camera_tilt": 20}
SPEED = None                                         # --speed 로 고른 전진 속도 (None = 고르지 않음. 속도가 섞여 있으면 멈춤)
SPEED_KEYS = ("speed_forward", "turn_outer", "turn_inner")
US_KEY = "ultrasonic"
FRAME_OFFSETS = [60, 39, 26, 17, 11, 7, 4, 2, 1, 0]  # 오래된 → 최신, 마지막은 0
US_OFFSETS = list(FRAME_OFFSETS)
US_MEDIAN = 3
US_CLIP_MM = 1000.0
VAL_RATIO = 0.2
SPLIT_SEED = 0
TRAIN_SEEDS = (0,)                                   # 12-07: 시드 1개로 (여러 개는 --seeds 0,1,2)
EPOCHS = 80
LR = 3e-4
BATCH = 64
AUGMENT = True
US_NOISE_MM = 10.0
US_SPIKE_P = 0.05
US_SPIKE_MM = 200.0
US_DROPOUT = 0.2
CLASS_W_MAX = 5.0
BACC_MIN_COUNT = 10
DROP_STOP = True
CONFIGS = ["image_only", "us_only", "fuse_A", "fuse_B", "fuse_C"]   # 쓸 수 있는 구성 전체
DEFAULT_CONFIGS = ["fuse_A", "fuse_B", "fuse_C"]     # 12-07: 기본은 fuse 3개만 (나머지는 --configs 로)
OUTPUT_DIR = Path("analysis/us_fusion")
MODEL_DIR = Path("model")
CPU_THREADS = 4

FWD, RIGHT, LEFT, STOP = 0, 1, 2, 3
ACTION_NAMES = ["FWD", "RIGHT", "LEFT", "STOP"]
NUM_ACTIONS = 4
IMG = 32


def check_offsets(offs, name):
    assert offs and offs == sorted(offs, reverse=True) and offs[-1] == 0 and min(offs) >= 0, \
        f"{name} 는 오래된→최신 순서의 0 이상 정수이고 마지막이 0 이어야 합니다: {offs}"


# ===================== 초음파 거르기 (주행 스크립트와 공용) =====================
class UltrasonicFilter:
    """제어 주기마다 step(raw_mm) 한 번. raw_mm < 0 (읽기 실패) 이면 직전 정상값.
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


# ===================== 데이터 =====================
def lap_index(path):
    m = re.match(r"lap_(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else -1


def compress_lap(name, frames, actions, us_raw, config):
    """정지 프레임 지운 시간축 + 초음파 거르기 + 학습 샘플 시점(use)"""
    a = actions
    moving = np.flatnonzero(a != STOP)
    keep = np.zeros(len(a), bool)
    keep[:moving[0]] = True                          # 출발 전 서 있는 화면 (이력 채우기용)
    keep[moving] = True                              # 움직인 프레임만 이어 붙임
    f, a, u = frames[keep], a[keep], us_raw[keep]
    flt = UltrasonicFilter()
    usn = np.array([flt.step(int(x)) for x in u], np.float32)
    use = np.zeros(len(a), bool)
    use[int(moving[0]):] = True                      # 학습 샘플 = 움직인 시점만
    diff = np.abs(f[1:].astype(np.int16) - f[:-1].astype(np.int16)).reshape(len(f) - 1, -1).mean(1)
    use &= ~np.r_[False, diff < 0.5]                 # 최신 화면이 직전과 같음 (카메라 늦게 들어옴) → 샘플에서 뺌
    if DROP_STOP:
        use &= a != STOP
    return dict(name=name, frames=f, actions=a, us_raw=u, usn=usn, use=use, config=config,
                raw_n=int(len(keep)), kept_n=int(keep.sum()), us_fail=int((us_raw < 0).sum()))


def load_laps(dirs):
    laps, skipped = [], []
    for d in dirs:
        root = d if os.path.isdir(d) else str(PROJECT_ROOT / d)
        files = sorted(glob.glob(os.path.join(root, "lap_*.npz")))
        if not files:
            print(f"[경고] {d} 에 lap_*.npz 가 없습니다")
        for p in files:
            name = f"{d}/{os.path.basename(p)}"
            if lap_index(p) < MIN_LAP_INDEX:
                skipped.append((name, f"번호가 {MIN_LAP_INDEX} 보다 작음 (옛 데이터)"))
                continue
            try:
                with np.load(p) as npz:
                    if US_KEY not in npz.files:
                        skipped.append((name, f"'{US_KEY}' 키 없음"))
                        continue
                    cfg = json.loads(str(npz["config"]))
                    frames, actions = npz["frames"].astype(np.uint8), npz["actions"].astype(np.int64)
                    us_raw = npz[US_KEY].astype(np.int64)
            except Exception as e:
                skipped.append((name, f"읽을 수 없음 {type(e).__name__}"))
                continue
            bad = {k: cfg.get(k) for k, v in REQUIRE.items() if cfg.get(k) != v}
            if bad:
                skipped.append((name, f"수집 설정이 다름 {bad} (기준 {REQUIRE})"))
                continue
            if SPEED is not None and cfg.get("speed_forward") != SPEED:
                skipped.append((name, f"전진 속도 {cfg.get('speed_forward')} (고른 속도 {SPEED})"))
                continue
            if not (len(frames) == len(actions) == len(us_raw)) or frames.shape[1:] != (3, IMG, IMG):
                skipped.append((name, f"길이·모양 이상 frames {frames.shape} actions {len(actions)} {US_KEY} {len(us_raw)}"))
                continue
            if not (actions != STOP).any():
                skipped.append((name, "움직인 기록 없음"))
                continue
            laps.append(compress_lap(name, frames, actions, us_raw, cfg))
    return laps, skipped


def build_samples(lap, f_offsets, u_offsets):
    idx = np.flatnonzero(lap["use"])
    X = lap["frames"][np.clip(idx[:, None] - np.asarray(f_offsets)[None], 0, None)]     # (M,10,3,32,32)
    U = lap["usn"][np.clip(idx[:, None] - np.asarray(u_offsets)[None], 0, None)]       # (M,10)
    return X, U.astype(np.float32), lap["actions"][idx]


def split_laps(laps):
    rng = np.random.default_rng(SPLIT_SEED)
    n_val = max(1, int(round(len(laps) * VAL_RATIO)))
    val = set(rng.choice(len(laps), n_val, replace=False).tolist())
    return [l for i, l in enumerate(laps) if i not in val], [l for i, l in enumerate(laps) if i in val]


# ===================== 모델 =====================
class LeNetTrunk(nn.Module):
    """W10 LeNet 의 합성곱 부분 (stack*3 채널 32x32 → 120)"""

    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 120, 5)
        self.pool = nn.AvgPool2d(2, 2)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        return self.relu(self.conv3(x)).reshape(x.size(0), 120)


class PolicyNet(nn.Module):
    """forward(image, us, us_mask=None).  image (B, n*3, 32, 32) [0,1], us (B, k) [0,1]"""

    def __init__(self, kind, n_frames, n_us):
        super().__init__()
        self.kind = kind
        self.use_img = kind != "us_only"
        self.use_us = kind != "image_only"
        if self.use_img:
            self.trunk = LeNetTrunk(n_frames * 3)
        if kind == "us_only":
            self.us = nn.Sequential(nn.Linear(n_us, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU())
            head_in = 32
        elif kind == "image_only":
            self.us, head_in = None, 120
        elif kind == "fuse_A":
            self.us, head_in = nn.Identity(), 120 + n_us
        elif kind == "fuse_B":
            self.us, head_in = nn.Sequential(nn.Linear(n_us, 16), nn.ReLU()), 120 + 16
        elif kind == "fuse_C":
            self.us = nn.Sequential(nn.Linear(n_us, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU())
            head_in = 120 + 16
        else:
            raise ValueError(kind)
        if kind == "us_only":
            self.fc1, self.fc2 = None, nn.Linear(head_in, NUM_ACTIONS)
        else:
            self.fc1, self.fc2 = nn.Linear(head_in, 84), nn.Linear(84, NUM_ACTIONS)
        self.relu = nn.ReLU()

    def forward(self, image, us, us_mask=None):
        feats = []
        if self.use_img:
            feats.append(self.trunk(image))
        if self.use_us:
            fu = self.us(us)
            if us_mask is not None and self.kind != "us_only":
                fu = fu * us_mask
            feats.append(fu)
        h = feats[0] if len(feats) == 1 else torch.cat(feats, 1)
        if self.fc1 is not None:
            h = self.relu(self.fc1(h))
        return self.fc2(h)


class ExportWrapper(nn.Module):
    """ONNX 용: 입력 2개 (image, ultrasonic) 그대로 받음"""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, image, ultrasonic):
        return self.net(image, ultrasonic)


# ===================== 증강 · 평가 =====================
def augment_images(x):
    """x: (B, n, 3, 32, 32) float [0,1]. n장 모두에 같은 변화 (좌우 반전 없음)"""
    B = x.shape[0]
    gain = 1 + (torch.rand(B, 1, 1, 1, 1, device=x.device) - 0.5) * 0.4
    bias = (torch.rand(B, 1, 1, 1, 1, device=x.device) - 0.5) * 0.2
    x = (x - 0.5) * gain + 0.5 + bias
    x = x + torch.randn_like(x) * 0.02
    flat = F.pad(x.reshape(B, -1, IMG, IMG), (2, 2, 2, 2), mode="replicate")
    dx = torch.randint(0, 5, (B,)).tolist()
    dy = torch.randint(0, 5, (B,)).tolist()
    flat = torch.stack([flat[i, :, dy[i]:dy[i] + IMG, dx[i]:dx[i] + IMG] for i in range(B)])
    return flat.reshape(x.shape).clamp(0, 1)


def augment_us(u):
    u = u + torch.randn_like(u) * (US_NOISE_MM / US_CLIP_MM)
    spike = torch.rand_like(u) < US_SPIKE_P
    u = torch.where(spike, u + (torch.rand_like(u) * 2 - 1) * (US_SPIKE_MM / US_CLIP_MM), u)
    return u.clamp(0, 1)


def recall(conf):
    return {ACTION_NAMES[i]: (float(100 * conf[i, i] / conf[i].sum()) if conf[i].sum() else None)
            for i in range(NUM_ACTIONS)}


def score_classes(y_val):
    c = np.bincount(y_val, minlength=NUM_ACTIONS)
    return [i for i in (FWD, RIGHT, LEFT) if c[i] >= BACC_MIN_COUNT] or [i for i in (FWD, RIGHT, LEFT) if c[i] > 0]


@torch.no_grad()
def predict(net, X, U):
    net.eval()
    out = []
    for s in range(0, len(X), 512):
        x = X[s:s + 512].float().div(255)
        out.append(net(x.reshape(len(x), -1, IMG, IMG), U[s:s + 512]))
    lg = torch.cat(out)
    if DROP_STOP:
        lg[:, STOP] = -torch.inf
    return lg.argmax(1).cpu().numpy()


def metrics_from_pred(pred, y, classes):
    conf = np.zeros((NUM_ACTIONS, NUM_ACTIONS), np.int64)
    np.add.at(conf, (y, pred), 1)
    rc = recall(conf)
    return {"val_acc": float(100 * (pred == y).mean()),
            "val_bacc": float(np.mean([rc[ACTION_NAMES[i]] for i in classes])),
            "recall": rc, "confusion": conf.tolist()}


# ===================== 학습 =====================
def train_all(args, device):
    laps, skipped = load_laps(args.data)
    reasons = {}
    for name, why in skipped:
        reasons.setdefault(why, []).append(name)
    for why, names in reasons.items():                  # 같은 이유는 한 줄로 묶어 출력
        print(f"  제외 {len(names)}개: {why}  ({os.path.basename(names[0])}" +
              (f" … {os.path.basename(names[-1])})" if len(names) > 1 else ")"))
    assert len(laps) >= 2, f"쓸 수 있는 바퀴가 {len(laps)}개입니다 (검증 분할에 2개 이상 필요)"
    speeds = sorted({tuple(l["config"].get(k) for k in SPEED_KEYS) for l in laps}, key=str)
    if len(speeds) > 1:
        raise SystemExit(f"수집 속도(전진, 회전 바깥, 회전 안쪽)가 섞여 있습니다: {speeds}\n"
                         "속도가 다른 바퀴를 섞어 학습하면 주행 속도를 하나로 정할 수 없습니다 → --speed 200 처럼 하나만 고르세요")
    print(f"수집 속도 (전진, 회전 바깥, 회전 안쪽) = {speeds[0]}")
    tr_laps, va_laps = split_laps(laps)
    raw, kept = sum(l["raw_n"] for l in laps), sum(l["kept_n"] for l in laps)
    fails = sum(l["us_fail"] for l in laps)
    print(f"바퀴 {len(laps)}개 → train {len(tr_laps)} / val {len(va_laps)}, 정지 프레임 삭제 {raw} → {kept}, "
          f"초음파 읽기 실패 {fails}개 (직전 정상값으로 채움)")

    def stack(ls):
        X, U, y = zip(*[build_samples(l, FRAME_OFFSETS, US_OFFSETS) for l in ls])
        return np.concatenate(X), np.concatenate(U), np.concatenate(y)

    X_tr, U_tr, y_tr = stack(tr_laps)
    X_va, U_va, y_va = stack(va_laps)
    classes = score_classes(y_va)
    cnt = np.bincount(y_tr, minlength=NUM_ACTIONS).astype(np.float64)
    class_w = np.zeros(NUM_ACTIONS)
    class_w[cnt > 0] = np.minimum(cnt.sum() / (NUM_ACTIONS * cnt[cnt > 0]), CLASS_W_MAX)
    print(f"샘플 train {len(y_tr)} {np.bincount(y_tr, minlength=4).tolist()} / val {len(y_va)} "
          f"{np.bincount(y_va, minlength=4).tolist()}  (전진/우/좌/정지)")
    print(f"점수에 쓰는 행동: {[ACTION_NAMES[i] for i in classes]}, 클래스 가중치 {np.round(class_w, 2).tolist()}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    collect_config = tr_laps[0]["config"]
    report = {"frame_offsets": FRAME_OFFSETS, "us_offsets": US_OFFSETS, "control_hz": collect_config.get("control_hz"),
              "collect_config": collect_config, "require": REQUIRE, "min_lap_index": MIN_LAP_INDEX,
              "speed": SPEED, "tag": args.tag,
              "us_filter": {"median": US_MEDIAN, "clip_mm": US_CLIP_MM, "invalid": "last valid (none yet -> clip)"},
              "augment": {"image": AUGMENT, "flip": False, "us_noise_mm": US_NOISE_MM, "us_spike_p": US_SPIKE_P,
                          "us_spike_mm": US_SPIKE_MM, "us_dropout": US_DROPOUT},
              "train": {"lr": LR, "epochs": args.epochs, "batch": BATCH, "seeds": args.seeds},
              "split": {"seed": SPLIT_SEED, "train_laps": [l["name"] for l in tr_laps],
                        "val_laps": [l["name"] for l in va_laps]},
              "skipped": skipped, "train_samples": int(len(y_tr)), "val_samples": int(len(y_va)),
              "score_classes": [ACTION_NAMES[i] for i in classes], "class_weights": class_w.tolist(),
              "validation_score": "mean recall over score_classes on validation laps (no mirroring)",
              "runs": {}}
    Xtr_t, Utr_t, ytr_t = (torch.from_numpy(X_tr).to(device), torch.from_numpy(U_tr).to(device),
                           torch.from_numpy(y_tr).to(device))
    Xva_t, Uva_t = torch.from_numpy(X_va).to(device), torch.from_numpy(U_va).to(device)
    shuf = torch.from_numpy(np.random.default_rng(123).permutation(len(y_va))).to(device)
    wt = torch.tensor(class_w, dtype=torch.float32, device=device)
    n_f, n_u = len(FRAME_OFFSETS), len(US_OFFSETS)

    for kind in args.configs:
        for seed in args.seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            net = PolicyNet(kind, n_f, n_u).to(device)
            opt = torch.optim.Adam(net.parameters(), lr=LR)
            loss_fn = nn.CrossEntropyLoss(weight=wt)
            key = f"{kind}_seed{seed}"
            best, hist, t0 = None, [], time.perf_counter()
            for ep in range(args.epochs):
                net.train()
                perm = torch.randperm(len(ytr_t), device=device)
                tot, nb = 0.0, 0
                for s in range(0, len(perm), BATCH):
                    ii = perm[s:s + BATCH]
                    x = Xtr_t[ii].float().div(255)
                    if AUGMENT:
                        x = augment_images(x)
                    u = augment_us(Utr_t[ii])
                    mask = (torch.rand(len(ii), 1, device=device) >= US_DROPOUT).float()
                    opt.zero_grad()
                    loss = loss_fn(net(x.reshape(len(ii), -1, IMG, IMG), u, mask), ytr_t[ii])
                    loss.backward()
                    opt.step()
                    tot, nb = tot + loss.item(), nb + 1
                m = metrics_from_pred(predict(net, Xva_t, Uva_t), y_va, classes)
                hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_acc": m["val_acc"], "val_bacc": m["val_bacc"]})
                if best is None or m["val_bacc"] > best["val_bacc"]:
                    ck = out / f"{key}_best_val_bacc.pt"
                    if net.use_us:
                        m["val_bacc_us_shuffled"] = metrics_from_pred(
                            predict(net, Xva_t, Uva_t[shuf]), y_va, classes)["val_bacc"]
                    best = {"epoch": ep + 1, **m, "checkpoint": str(ck)}
                    torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                                "kind": kind, "seed": seed, "epoch": ep + 1, "metrics": m,
                                "frame_offsets": FRAME_OFFSETS, "us_offsets": US_OFFSETS,
                                "action_names": ACTION_NAMES, "drop_stop": DROP_STOP,
                                "collect_config": collect_config}, ck)
            report["runs"][key] = {"config": kind, "seed": seed, "best": best, "history": hist,
                                   "training_seconds": time.perf_counter() - t0}
            r = best["recall"]
            sh = best.get("val_bacc_us_shuffled")
            print(f"  {key:<17} best ep {best['epoch']:2d}  점수 {best['val_bacc']:6.2f}%  acc {best['val_acc']:6.2f}%  "
                  f"(전진 {r['FWD'] or 0:5.1f} / 좌 {r['LEFT'] or 0:5.1f})"
                  + (f"  초음파 섞으면 {sh:6.2f}%" if sh is not None else "")
                  + f"  {report['runs'][key]['training_seconds']:.0f}s", flush=True)
            (out / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def summarize(report):
    print("\n[요약] 시드 평균 ± 표준편차 (같은 검증 바퀴)")
    print("  구성        점수(%)          정확도(%)      초음파 섞었을 때 점수 하락(%p)")
    means = {}
    for kind in CONFIGS:
        runs = [r for r in report["runs"].values() if r["config"] == kind]
        if not runs:
            continue
        b = np.array([r["best"]["val_bacc"] for r in runs])
        a = np.array([r["best"]["val_acc"] for r in runs])
        sd = lambda v: f"{v.std(ddof=1):.2f}" if len(v) > 1 else "-"
        drop = [r["best"]["val_bacc"] - r["best"]["val_bacc_us_shuffled"] for r in runs
                if r["best"].get("val_bacc_us_shuffled") is not None]
        means[kind] = b.mean()
        print(f"  {kind:<11} {b.mean():6.2f} ± {sd(b):<6} {a.mean():6.2f} ± {sd(a):<6}  "
              + (f"{np.mean(drop):+.2f}" if drop else "-"))
    return means


# ===================== 내보내기 =====================
def export(report, config, model_dir, tag=None, name=None):
    import onnx
    import onnxruntime as ort
    tag = tag if tag is not None else report.get("tag")
    runs = {k: r for k, r in report["runs"].items() if r["config"].startswith("fuse_")}
    if not runs:
        print("[내보내기] fuse_* 결과가 없어 건너뜀")
        return None
    if config is None:
        means = {c: np.mean([r["best"]["val_bacc"] for r in runs.values() if r["config"] == c])
                 for c in {r["config"] for r in runs.values()}}
        config = max(means, key=means.get)
    key, run = max(((k, r) for k, r in runs.items() if r["config"] == config), key=lambda kr: kr[1]["best"]["val_bacc"])
    best = run["best"]
    ck_path = Path(best["checkpoint"])
    if not ck_path.is_absolute():
        ck_path = PROJECT_ROOT / ck_path
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    f_offs, u_offs = list(ck["frame_offsets"]), list(ck["us_offsets"])
    net = PolicyNet(ck["kind"], len(f_offs), len(u_offs)).eval()
    net.load_state_dict(ck["state_dict"], strict=True)
    wrap = ExportWrapper(net).eval()

    # 실제 검증 바퀴로 torch / onnxruntime 대조용 입력
    laps, _ = load_laps(sorted({n.rsplit("/", 1)[0] for n in report["split"]["val_laps"]}))
    lap = next(l for l in laps if l["name"] in report["split"]["val_laps"])
    X, U, _ = build_samples(lap, f_offs, u_offs)
    sel = np.linspace(0, len(X) - 1, min(16, len(X))).astype(int)
    xi = np.ascontiguousarray(X[sel].astype(np.float32).reshape(len(sel), -1, IMG, IMG) / 255)
    ui = np.ascontiguousarray(U[sel].astype(np.float32))

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    # 파일 이름: --name 으로 준 이름 그대로 (예: spd200), 없으면 us_<구성>[_<꼬리표>]_s<시드>e<에폭>
    name = name or (f"us_{ck['kind']}" + (f"_{tag}" if tag else "") + f"_s{ck['seed']}e{ck['epoch']}")
    onnx_path, json_path = model_dir / f"{name}.onnx", model_dir / f"{name}.json"
    window = max(max(f_offs), max(u_offs)) + 1
    if json_path.exists():                                  # 같은 이름이 있으면 덮어씀 → 무엇을 덮는지 알림
        try:
            old = json.loads(json_path.read_text(encoding="utf-8"))
            print(f"[알림] {json_path.name} 이 이미 있어 덮어씁니다 (이전: {old.get('model_config')} 에폭 {old.get('best_epoch')}, "
                  f"점수 {old.get('val_balanced_acc'):.2f}%, 속도 {old.get('collect_config', {}).get('speed_forward')})")
        except Exception:
            print(f"[알림] {json_path.name} 이 이미 있어 덮어씁니다")
    with tempfile.TemporaryDirectory(prefix=".export-", dir=model_dir) as tmp:
        t_onnx = Path(tmp) / onnx_path.name
        torch.onnx.export(wrap, (torch.from_numpy(xi[:1]), torch.from_numpy(ui[:1])), str(t_onnx),
                          input_names=["image", "ultrasonic"], output_names=["logits"], opset_version=20,
                          dynamo=False, dynamic_axes={"image": {0: "batch"}, "ultrasonic": {0: "batch"},
                                                      "logits": {0: "batch"}})
        model = onnx.load(t_onnx)
        onnx.checker.check_model(model)
        opset = max(i.version for i in model.opset_import if i.domain in ("", "ai.onnx"))
        if model.ir_version > 10 or opset > 20:
            raise RuntimeError(f"로봇 런타임(onnxruntime 1.18) 범위 초과: IR {model.ir_version}, opset {opset}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(t_onnx), so, providers=["CPUExecutionProvider"])
        names = [i.name for i in sess.get_inputs()]
        if names != ["image", "ultrasonic"]:
            raise RuntimeError(f"ONNX 입력 이름이 다릅니다: {names}")
        max_diff = 0.0
        for b in (slice(0, 1), slice(None)):
            o = sess.run(None, {"image": xi[b], "ultrasonic": ui[b]})[0]
            with torch.no_grad():
                t = wrap(torch.from_numpy(xi[b]), torch.from_numpy(ui[b])).numpy()
            np.testing.assert_allclose(o, t, rtol=1e-4, atol=1e-4)
            np.testing.assert_array_equal(o[:, :3].argmax(1), t[:, :3].argmax(1))
            max_diff = max(max_diff, float(np.abs(o - t).max()))
        cc = ck["collect_config"]
        hz = cc.get("control_hz", 30)
        cfg = {
            "onnx": onnx_path.name,
            "inputs": {"image": [1, len(f_offs) * 3, IMG, IMG], "ultrasonic": [1, len(u_offs)]},
            "stack": window,
            "_stack_note": (f"예전 주행 스크립트(입력 1개)가 시작 전 채널 검사에서 멈추도록 기록 창 길이({window})를 적음. "
                            "입력 2개를 넣는 주행 스크립트로 돌릴 것"),
            "frame_offsets": f_offs, "frame_offsets_sec": [round(o / hz, 3) for o in f_offs],
            "ultrasonic_offsets": u_offs, "history_frames": window,
            "preprocess": ("camera BGR -> cv2.resize(32x32, INTER_AREA) -> RGB -> CHW uint8; keep the last "
                           f"{window} control-step frames; take frames {f_offs} steps ago (oldest->newest) -> "
                           f"({len(f_offs) * 3},32,32) float32 / 255; before start, fill history with standing frames"),
            "ultrasonic_preprocess": {
                "source": "Ctrl_Ulatist_Switch(1); read_data_array(0x1b,1)[0] << 8 | read_data_array(0x1a,1)[0] [mm], -1 on failure",
                "per_control_step": (f"raw<0 -> last valid (none yet -> {US_CLIP_MM:g}) -> median of last {US_MEDIAN} -> "
                                     f"clip 0..{US_CLIP_MM:g} -> /{US_CLIP_MM:g}  (= UltrasonicFilter in "
                                     "notebooks/W10_train_us_fusion.py)"),
                "history": f"keep the filtered values of the last {window} steps; take {u_offs} steps ago (oldest->newest)",
                "median": US_MEDIAN, "clip_mm": US_CLIP_MM},
            "control_hz": hz, "action_names": ck["action_names"], "collect_config": cc,
            "train_preprocess": {"DROP_STOP": ck["drop_stop"], "timeline": "stop frames removed, pre-start standing frames kept"},
            "model_config": ck["kind"], "tag": tag, "data_speed": report.get("speed"),
            "best_epoch": ck["epoch"], "seed": ck["seed"], "selection": "val_bacc",
            "val_acc": best["val_acc"], "val_balanced_acc": best["val_bacc"],
            "val_bacc_us_shuffled": best.get("val_bacc_us_shuffled"),
            "validation_score": report["validation_score"], "score_classes": report["score_classes"],
            "train_samples": report["train_samples"], "val_samples": report["val_samples"],
            "split": report["split"],
            "source_checkpoint": (ck_path.resolve().relative_to(PROJECT_ROOT).as_posix()
                                  if ck_path.resolve().is_relative_to(PROJECT_ROOT) else ck_path.name),
            "source_checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
            "onnx_validation": {"ir_version": model.ir_version, "opset": opset, "max_abs_diff": max_diff,
                                "test_samples": int(len(sel)), "argmax_matches": True},
        }
        (Path(tmp) / json_path.name).write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(t_onnx, onnx_path)
        os.replace(Path(tmp) / json_path.name, json_path)
    print(f"\n[내보내기] {key} (ep {ck['epoch']}): 점수 {best['val_bacc']:.2f}% / 초음파 섞으면 "
          f"{best.get('val_bacc_us_shuffled', float('nan')):.2f}%")
    print(f"  ONNX 입력 image {cfg['inputs']['image']} + ultrasonic {cfg['inputs']['ultrasonic']}, "
          f"IR {model.ir_version}, opset {opset}, torch/onnx 최대 차이 {max_diff:.2e}")
    print(f"  저장 {onnx_path} / {json_path.name}")
    return onnx_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=",".join(DATA_DIRS), help="lap_*.npz 폴더 (쉼표로 여러 개)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--seeds", default=",".join(map(str, TRAIN_SEEDS)))
    ap.add_argument("--configs", default=",".join(DEFAULT_CONFIGS))
    ap.add_argument("--out", default=str(OUTPUT_DIR))
    ap.add_argument("--model-dir", default=str(MODEL_DIR))
    ap.add_argument("--export-config", choices=[c for c in CONFIGS if c.startswith("fuse_")])
    ap.add_argument("--export-only", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--speed", type=int, help="이 전진 속도(config 의 speed_forward)로 모은 바퀴만 사용. 예: --speed 200")
    ap.add_argument("--tag", help="내보내는 모델 이름에 넣을 꼬리표. 예: --tag spd200 → us_fuse_A_spd200_s0e17")
    ap.add_argument("--name", help="내보낼 모델 파일 이름 (확장자 없이). 예: --name spd200 → model/spd200.onnx/.json (같은 이름은 덮어씀)")
    args = ap.parse_args()
    os.chdir(PROJECT_ROOT)
    global SPEED
    SPEED = args.speed
    args.data = [d for d in args.data.split(",") if d]
    args.seeds = [int(s) for s in args.seeds.split(",") if s]
    args.configs = [c for c in args.configs.split(",") if c]
    unknown = [c for c in args.configs if c not in CONFIGS]
    if unknown:
        ap.error(f"모르는 구성 {unknown} (가능: {CONFIGS})")
    check_offsets(FRAME_OFFSETS, "FRAME_OFFSETS")
    check_offsets(US_OFFSETS, "US_OFFSETS")
    if args.export_only:
        report = json.loads((Path(args.out) / "results.json").read_text(encoding="utf-8"))
        if SPEED is None:
            SPEED = report.get("speed")                  # 학습 때 고른 속도를 그대로
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(CPU_THREADS)
        print("Device:", device, "| torch", torch.__version__)
        report = train_all(args, device)
    summarize(report)
    if not args.no_export:
        export(report, args.export_config, args.model_dir, args.tag, args.name)


if __name__ == "__main__":
    main()
