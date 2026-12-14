#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Raspbot Studio — PC에서 실행하는 학습 · 주행 프로그램 (인터넷 없이 동작)

실행:  python raspbot_studio.py     (또는 run_studio.bat 더블클릭)
브라우저가 http://127.0.0.1:8777 로 열립니다.

필요한 것: Python, numpy, torch, onnx  (onnxruntime이 있으면 내보낸 모델을 검증합니다)
"""
import base64, collections, glob, io, json, os, re, shutil, sys, threading, time, urllib.request, urllib.error, webbrowser, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

PORT = 8777
AGENT_PORT = 8765
HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "studio_data")


# ======================================================================
#  학습 (데이터 읽기 → 전처리 → 학습 → ONNX / JSON 저장)
# ======================================================================
FORWARD, RIGHT, LEFT, STOP, ARC_LEFT, ARC_RIGHT, REVERSE = 0, 1, 2, 3, 4, 5, 6
ACTION_NAMES = ["forward", "right", "left", "stop", "arc_left", "arc_right", "reverse"]
ACTION_KR = ["전진", "우회전", "좌회전", "정지", "완만한 좌", "완만한 우", "후진"]
N_ACTIONS = len(ACTION_NAMES)
CONFIG_KEYS = ("control_hz", "img_w", "img_h", "camera_pan", "camera_tilt", "speed_forward",
               "turn_outer", "turn_inner", "arc_outer", "arc_inner", "speed_reverse")

# 설정 항목: (키, 묶음, 이름, 종류, 기본값, 범위/선택지, 설명)
SCHEMA = [
    ("action_set", "데이터", "학습할 행동", "choice", "flr", [["flr", "전진 · 좌회전 · 우회전만"], ["all", "파일에 있는 모든 이동 행동"]],
     "전진/좌/우만 고르면 완만한 회전, 후진으로 기록된 샘플은 학습에서 빠집니다."),
    ("min_class_pct", "데이터", "행동 최소 비율 (%)", "float", 0.5, [0, 10, 0.1],
     "전체에서 이 비율보다 적은 행동은 모델 출력에서 뺍니다. 우회전이 적어서 빠진다면 낮추세요."),
    ("max_stop_ticks", "데이터", "바퀴당 중간 정지 허용 (주기, 0 = 제한 없음)", "int", 0, [0, 500, 1],
     "주행 중간에 멈춘 주기가 이보다 많은 바퀴는 통째로 뺍니다. 들쭉날쭉한 시범을 걸러 냅니다."),
    ("val_pct", "데이터", "검증용 바퀴 비율 (%)", "float", 20, [5, 50, 1],
     "바퀴(파일) 단위로 떼어 둡니다. 바퀴가 적으면 검증 정확도를 믿기 어렵습니다."),
    ("adj_from", "데이터", "가중치 조절할 lap 번호 — 시작 (0 = 끔)", "int", 0, [0, 9999, 1],
     "파일 이름 lap_번호_... 의 번호 기준입니다. 예: 조정 데이터가 lap 310~474면 시작 310, 끝 474."),
    ("adj_to", "데이터", "가중치 조절할 lap 번호 — 끝", "int", 0, [0, 9999, 1],
     "이 번호까지 포함합니다."),
    ("adj_weight", "데이터", "그 lap들의 가중치", "float", 1.0, [0, 3, 0.05],
     "1 = 다른 바퀴와 같음, 0.3 = 영향 30%, 0 = 학습에서 사실상 제외, 2 = 두 배. 상자에 붙어 달리면 0.2~0.5로 낮춰 보세요."),
    ("final_all", "데이터", "마지막에 모든 데이터로 다시 학습", "bool", False, None,
     "먼저 검증용을 떼어 놓고 학습해 가장 좋은 에폭 수를 찾은 뒤, 검증용까지 합친 전체 데이터로 그 에폭 수만큼 처음부터 다시 학습해 그 모델을 저장합니다. 화면의 정확도는 첫 학습의 값이고, 시간은 약 두 배 걸립니다."),

    ("label_shift", "전처리", "라벨 당김 (주기)", "int", 3, [0, 15, 1],
     "프레임 t의 정답을 t+N 주기의 행동으로 씁니다. 사람의 반응 지연과 추론 지연을 보정합니다. 코너에서 늦게 꺾으면 올리고, 너무 일찍 꺾으면 내리세요. 결과에 가장 큰 영향을 주는 값입니다."),
    ("smooth_window", "전처리", "라벨 다듬기 창 (주기, 1 = 끔)", "int", 5, [1, 15, 2],
     "앞뒤 N개의 다수결로 한두 주기 끼어든 행동을 지웁니다. 톡톡 누르는 짧은 보정을 살리려면 1 또는 3으로 낮추세요."),
    ("post_stop_skip", "전처리", "정지 직후 제외 (주기)", "int", 0, [0, 30, 1],
     "정지 뒤 다시 가속하는 구간은 실제 자율주행과 속도가 다릅니다. 그 N주기를 학습에서 뺍니다."),
    ("stack", "전처리", "쌓는 프레임 수", "int", 5, [1, 10, 1],
     "최근 N장을 함께 넣습니다. 움직임(속도, 회전 중인지)을 알려 줍니다. 1이면 한 장만 봅니다."),
    ("crop_top", "전처리", "위쪽 자르기 (줄)", "int", 4, [0, 16, 1],
     "영상 위쪽 N줄(벽 위 배경)을 버립니다. 벽 색이 잘리면 줄이세요."),
    ("use_ultrasonic", "전처리", "초음파 값을 입력에 사용", "bool", True, None,
     "정면 거리 값을 모델에 함께 넣습니다. 끈 모델과 실제 주행으로 비교해 보세요."),
    ("ultra_median", "전처리", "초음파 중간값 창 (1 = 끔)", "int", 3, [1, 9, 2],
     "최근 N개의 중간값으로 튀는 값을 거릅니다."),
    ("ultra_max_mm", "전처리", "초음파 상한 (mm)", "int", 1000, [200, 3000, 50],
     "이보다 큰 값은 상한으로 자릅니다."),

    ("epochs", "학습", "최대 에폭", "int", 40, [1, 300, 1], "전체 데이터를 반복해서 보는 횟수의 상한입니다."),
    ("patience", "학습", "조기 종료 인내 (에폭)", "int", 8, [1, 100, 1],
     "검증 손실이 이만큼 나아지지 않으면 멈추고, 가장 좋았던 시점의 모델을 씁니다."),
    ("lr", "학습", "학습률", "float", 0.001, [0.00001, 0.1, 0.0001], "크면 빨리 배우지만 불안정해집니다."),
    ("batch_size", "학습", "배치 크기", "int", 64, [8, 512, 8], ""),
    ("class_weight_power", "학습", "적은 행동 보정 강도 (0 ~ 1)", "float", 0.5, [0, 1, 0.1],
     "0 = 보정 없음, 1 = 행동별 비중을 완전히 같게. 우회전처럼 적은 행동을 모델이 안 쓰면 올리고, 직선에서 흔들리면 내리세요."),
    ("augment", "학습", "증강 (밝기 · 대비 · 1~2픽셀 이동)", "bool", True, None,
     "조명과 위치의 작은 차이에 덜 민감해집니다. 색상은 바꾸지 않습니다."),
    ("dropout", "학습", "드롭아웃", "float", 0.3, [0, 0.8, 0.05], "과적합을 줄입니다."),
    ("label_smoothing", "학습", "라벨 스무딩", "float", 0.1, [0, 0.4, 0.05],
     "코너 경계처럼 사람도 애매한 구간을 지나치게 확신하지 않게 합니다."),
    ("weight_decay", "학습", "가중치 감쇠", "float", 0.0001, [0, 0.01, 0.0001], ""),
    ("width", "학습", "모델 크기 (첫 층 필터 수)", "int", 16, [4, 64, 4], "16이면 충분합니다. 키워도 결과는 거의 같습니다."),
    ("seed", "학습", "시드", "int", 0, [0, 9999, 1], "같은 설정이라도 시드에 따라 결과가 조금 다릅니다."),
]
DEFAULTS = {s[0]: s[4] for s in SCHEMA}


def clean_params(raw):
    p = dict(DEFAULTS)
    for key, _, _, kind, default, rng, _ in SCHEMA:
        if key not in (raw or {}):
            continue
        v = raw[key]
        try:
            if kind == "bool":
                v = bool(v)
            elif kind == "choice":
                v = v if v in [o[0] for o in rng] else default
            else:
                v = float(v)
                v = max(rng[0], min(rng[1], v))
                if kind == "int":
                    v = int(round(v))
        except Exception:
            v = default
        p[key] = v
    return p


def read_lap(path):
    """(lap dict, None) 또는 (None, 제외 이유)"""
    name = os.path.basename(path)
    try:
        with np.load(path, allow_pickle=False) as d:
            frames = d["frames"]
            actions = d["actions"].astype(np.int64)
            cfg = json.loads(str(d["config"]))
            ultra = d["ultrasonic"].astype(np.float32) if "ultrasonic" in d.files else None
    except Exception as e:
        return None, f"읽을 수 없음 ({type(e).__name__})"
    if frames.ndim != 4 or frames.shape[1] != 3 or frames.dtype != np.uint8:
        return None, f"영상 형식이 다름 {frames.shape}"
    if len(frames) != len(actions) or (ultra is not None and len(ultra) != len(actions)):
        return None, "배열 길이가 서로 다름"
    if len(actions) == 0 or actions.min() < 0 or actions.max() >= N_ACTIONS:
        return None, "알 수 없는 행동 번호"
    return dict(name=name, frames=frames, actions=actions, ultra=ultra, cfg=cfg,
                key=tuple(cfg.get(k) for k in CONFIG_KEYS)), None


def interior_stops(a):
    mv = np.flatnonzero(a != STOP)
    return 0 if mv.size == 0 else int((a[mv[0]:mv[-1] + 1] == STOP).sum())


def scan_dataset(folder):
    """올린 데이터 요약 (화면 표시용)"""
    files = sorted(glob.glob(os.path.join(folder, "*.npz")))
    groups, skipped = {}, []
    for p in files:
        lap, why = read_lap(p)
        if lap is None:
            skipped.append([os.path.basename(p), why])
            continue
        g = groups.setdefault(lap["key"], dict(config=dict(zip(CONFIG_KEYS, lap["key"])), laps=0, ticks=0,
                                               counts=[0] * N_ACTIONS, stops=[], no_ultra=0))
        g["laps"] += 1
        g["ticks"] += len(lap["actions"])
        c = np.bincount(lap["actions"], minlength=N_ACTIONS)
        g["counts"] = [int(x + y) for x, y in zip(g["counts"], c)]
        g["stops"].append(interior_stops(lap["actions"]))
        g["no_ultra"] += int(lap["ultra"] is None)
    out = []
    for g in sorted(groups.values(), key=lambda x: -x["laps"]):
        s = np.array(g.pop("stops"))
        g["stop_median"], g["stop_p90"] = float(np.median(s)), float(np.percentile(s, 90))
        g["seconds"] = round(g["ticks"] / float(g["config"]["control_hz"] or 30), 1)
        out.append(g)
    return dict(files=len(files), groups=out, skipped=skipped, action_names=ACTION_KR)


def smooth_labels(a, window):
    if window <= 1:
        return a.copy()
    half = window // 2
    out = a.copy()
    for i in range(len(a)):
        counts = np.bincount(a[max(0, i - half): i + half + 1], minlength=N_ACTIONS)
        if counts[a[i]] < counts.max():
            out[i] = int(counts.argmax())
    return out


def clean_ultrasonic(u, median, max_mm):
    u = u.astype(np.float32).copy()
    bad = u <= 0
    if bad.all():
        return np.full(len(u), float(max_mm), np.float32)
    last = u[~bad][0]
    for i in range(len(u)):
        if bad[i]:
            u[i] = last
        else:
            last = u[i]
    if median > 1:
        out = u.copy()
        for i in range(len(u)):
            out[i] = np.median(u[max(0, i - median + 1): i + 1])
        u = out
    return u


class TrainStopped(Exception):
    pass


def train_model(folder, out_dir, raw_params, name, report, should_stop):
    """report(kind, payload) 로 진행 상황을 알립니다.  kind: 'log' | 'epoch' | 'phase'"""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    P = clean_params(raw_params)
    np.random.seed(P["seed"])
    torch.manual_seed(P["seed"])
    report("phase", "데이터 읽는 중")

    laps, skipped = [], []
    for path in sorted(glob.glob(os.path.join(folder, "*.npz"))):
        lap, why = read_lap(path)
        if lap is None:
            skipped.append((os.path.basename(path), why))
        elif len(lap["actions"]) < P["stack"] + P["label_shift"] + 1:
            skipped.append((lap["name"], "너무 짧음"))
        elif P["use_ultrasonic"] and lap["ultra"] is None:
            skipped.append((lap["name"], "초음파 값이 없음"))
        else:
            laps.append(lap)
    if not laps:
        raise RuntimeError("쓸 수 있는 파일이 없습니다. " + "; ".join(f"{n}: {w}" for n, w in skipped[:5]))

    counts = collections.Counter(l["key"] for l in laps)
    main_key = counts.most_common(1)[0][0]
    for l in laps:
        if l["key"] != main_key:
            diff = [k for k, a, b in zip(CONFIG_KEYS, l["key"], main_key) if a != b]
            skipped.append((l["name"], "녹화 설정이 다름: " + ", ".join(diff)))
    laps = [l for l in laps if l["key"] == main_key]
    rec_config = dict(zip(CONFIG_KEYS, main_key))
    if P["max_stop_ticks"] > 0:
        for l in laps:
            n = interior_stops(l["actions"])
            if n > P["max_stop_ticks"]:
                skipped.append((l["name"], f"중간 정지 {n}주기"))
        laps = [l for l in laps if interior_stops(l["actions"]) <= P["max_stop_ticks"]]
    if not laps:
        raise RuntimeError("조건에 맞는 바퀴가 없습니다. '바퀴당 중간 정지 허용' 값을 확인하세요.")
    H, W = laps[0]["frames"].shape[2], laps[0]["frames"].shape[3]
    STACK, CROP = P["stack"], min(P["crop_top"], H - 8)
    report("log", f"사용할 바퀴 {len(laps)}개, 제외 {len(skipped)}개 · 녹화 설정 {rec_config}")

    # ----- 전처리: 바퀴마다 (프레임 인덱스 묶음, 초음파 묶음, 정답) -----
    report("phase", "전처리 중")
    move_set = (FORWARD, LEFT, RIGHT) if P["action_set"] == "flr" else (FORWARD, RIGHT, LEFT, ARC_LEFT, ARC_RIGHT, REVERSE)
    offsets = np.arange(-(STACK - 1), 1)
    base = 0
    for lap in laps:
        a = smooth_labels(lap["actions"], P["smooth_window"])
        n = len(a) - P["label_shift"]
        target = a[P["label_shift"]:P["label_shift"] + n]
        keep = np.isin(target, move_set)
        if P["post_stop_skip"] > 0:                       # 정지가 끝난 뒤 N주기는 제외
            since = np.full(len(a), 10 ** 6)
            run = 10 ** 6
            for i in range(len(a)):
                run = 0 if a[i] == STOP else run + 1
                since[i] = run
            first_move = int(np.argmax(a != STOP)) if (a != STOP).any() else 0
            late = np.arange(len(a)) > first_move + P["post_stop_skip"]
            keep &= ~((since[P["label_shift"]:P["label_shift"] + n] <= P["post_stop_skip"]) & late[P["label_shift"]:P["label_shift"] + n])
        src = np.clip(np.arange(n)[:, None] + offsets[None, :], 0, None)[keep]
        lap["src"] = src + base
        if P["use_ultrasonic"]:
            lap["u"] = clean_ultrasonic(lap["ultra"], P["ultra_median"], P["ultra_max_mm"])[src].astype(np.float32)
        else:
            lap["u"] = np.zeros((len(src), STACK), np.float32)
        lap["y"] = target[keep]
        m_no = re.match(r"lap_(\d+)", lap["name"])
        in_adj = (P["adj_from"] > 0 and m_no is not None and P["adj_from"] <= int(m_no.group(1)) <= max(P["adj_from"], P["adj_to"]))
        lap["adj"] = bool(in_adj)
        lap["w"] = np.full(len(lap["y"]), float(P["adj_weight"]) if in_adj else 1.0, np.float32)
        lap["base"], lap["n_frames"] = base, len(lap["frames"])
        base += len(lap["frames"])
    FR = np.concatenate([l["frames"] for l in laps])          # 모든 프레임 (N, 3, H, W) uint8
    for l in laps:
        del l["frames"]

    all_y = np.concatenate([l["y"] for l in laps])
    if len(all_y) == 0:
        raise RuntimeError("학습할 샘플이 없습니다. '학습할 행동' 설정이 데이터와 맞는지 확인하세요.")
    cnt_all = np.bincount(all_y, minlength=N_ACTIONS)
    classes = [c for c in move_set if cnt_all[c] >= max(1, P["min_class_pct"] / 100.0 * len(all_y))]
    for c in move_set:
        if c not in classes and cnt_all[c] > 0:
            report("log", f"[참고] '{ACTION_KR[c]}' 샘플이 {cnt_all[c]}개뿐이라 모델 출력에서 제외합니다.")
    if len(classes) < 2:
        have = ", ".join(f"{ACTION_KR[c]} {cnt_all[c]}개" for c in range(N_ACTIONS) if cnt_all[c])
        raise RuntimeError(f"학습할 행동이 두 가지 이상 필요합니다. 데이터에 있는 행동: {have}")
    to_index = {c: i for i, c in enumerate(classes)}
    for l in laps:
        m = np.isin(l["y"], classes)
        l["src"], l["u"], l["w"] = l["src"][m], l["u"][m], l["w"][m]
        l["y"] = np.array([to_index[c] for c in l["y"][m]], dtype=np.int64)
    laps = [l for l in laps if len(l["y"]) > 0]

    order = np.random.RandomState(P["seed"]).permutation(len(laps))
    if len(laps) >= 2:
        n_val = min(len(laps) - 1, max(1, int(round(len(laps) * P["val_pct"] / 100.0))))
        val_laps = [laps[i] for i in order[:n_val]]
        train_laps = [laps[i] for i in order[n_val:]]
        cat = lambda ls, k: np.concatenate([l[k] for l in ls])
        Str, Utr, Ytr = cat(train_laps, "src"), cat(train_laps, "u"), cat(train_laps, "y")
        Sva, Uva, Yva = cat(val_laps, "src"), cat(val_laps, "u"), cat(val_laps, "y")
        Wtr, Wva = cat(train_laps, "w"), cat(val_laps, "w")
        split_note = "by lap"
    else:
        report("log", "[경고] 바퀴가 하나뿐이라 앞부분으로 학습하고 뒷부분으로 검증합니다. 검증 결과를 믿기 어렵습니다.")
        l = laps[0]
        cut = max(1, int(len(l["y"]) * (1 - P["val_pct"] / 100.0)))
        Str, Utr, Ytr = l["src"][:cut], l["u"][:cut], l["y"][:cut]
        Sva, Uva, Yva = l["src"][cut:], l["u"][cut:], l["y"][cut:]
        Wtr, Wva = l["w"][:cut], l["w"][cut:]
        train_laps, val_laps, split_note = [l], [l], "single lap, split by time"
    if len(Yva) == 0 or len(Ytr) < 2:
        raise RuntimeError("샘플이 너무 적습니다.")

    tr_frames = np.concatenate([FR[l["base"]:l["base"] + l["n_frames"]][:, :, CROP:, :] for l in train_laps]).astype(np.float32)
    MEAN = tr_frames.mean(axis=(0, 2, 3))
    STD = np.maximum(tr_frames.std(axis=(0, 2, 3)), 1e-3)
    del tr_frames

    n_cls = len(classes)
    ctr, cva = np.bincount(Ytr, minlength=n_cls), np.bincount(Yva, minlength=n_cls)
    report("log", f"학습용 바퀴 {len(train_laps)}개 · 샘플 {len(Ytr)}개 / 검증용 바퀴 {len(val_laps)}개 · 샘플 {len(Yva)}개")
    n_adj = sum(1 for l in laps if l.get("adj"))
    if P["adj_from"] > 0:
        report("log", f"가중치 조절: lap {P['adj_from']}~{max(P['adj_from'], P['adj_to'])} 에 해당하는 바퀴 {n_adj}개에 가중치 {P['adj_weight']} 적용")
    report("log", " · ".join(f"{ACTION_KR[c]} {ctr[i]}개 ({ctr[i] * 100 / len(Ytr):.1f}%)" for i, c in enumerate(classes)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    FR_dev = None
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        try:                                                    # 모든 프레임을 GPU 메모리에 한 번만 올려 둠
            free_b, _ = torch.cuda.mem_get_info()
            if FR.nbytes < free_b * 0.6:
                FR_dev = torch.from_numpy(FR).to(device)
        except Exception:
            FR_dev = None
        report("log", f"학습 장치: GPU ({torch.cuda.get_device_name(0)})"
                      + (" · 프레임을 GPU 메모리에 올림" if FR_dev is not None else " · GPU 메모리가 부족해 프레임은 배치마다 보냄"))
    else:
        report("log", "학습 장치: CPU")
    w0 = P["width"]
    ultra_max = float(P["ultra_max_mm"])
    use_ultra = P["use_ultrasonic"]

    class DriveNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).repeat(STACK).view(1, STACK * 3, 1, 1))
            self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).repeat(STACK).view(1, STACK * 3, 1, 1))
            blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
            self.conv = nn.Sequential(blk(STACK * 3, w0), blk(w0, w0 * 2), blk(w0 * 2, w0 * 4))
            with torch.no_grad():
                n_feat = self.conv(torch.zeros(1, STACK * 3, H - CROP, W)).numel()
            self.ultra = nn.Sequential(nn.Linear(STACK, 16), nn.ReLU()) if use_ultra else None
            self.head = nn.Sequential(nn.Linear(n_feat + (16 if use_ultra else 0), 64), nn.ReLU(),
                                      nn.Dropout(P["dropout"]), nn.Linear(64, n_cls))

        def forward(self, image, ultrasonic=None):
            x = image[:, :, CROP:, :]
            x = (x - self.mean) / self.std
            x = self.conv(x).flatten(1)
            if self.ultra is not None:
                u = torch.clamp(ultrasonic, 0.0, ultra_max) / ultra_max
                x = torch.cat([x, self.ultra(u)], dim=1)
            return self.head(x)

    def batch(S, U, idx):
        if FR_dev is not None:
            sel = torch.from_numpy(S[idx]).to(device)
            img = FR_dev[sel].reshape(len(idx), STACK * 3, H, W).float()
            return img, torch.from_numpy(U[idx]).to(device)
        img = torch.from_numpy(FR[S[idx]].reshape(len(idx), STACK * 3, H, W)).to(device).float()
        return img, torch.from_numpy(U[idx]).to(device)

    def augment(img, ult):
        b = img.shape[0]
        gain = 1.0 + (torch.rand(b, 1, 1, 1, device=img.device) - 0.5) * 0.4
        bias = (torch.rand(b, 1, 1, 1, device=img.device) - 0.5) * 40.0
        img = (img * gain + bias).clamp(0.0, 255.0)
        dy, dx = np.random.randint(-2, 3, size=2)
        if dy or dx:
            img = F.pad(img, (2, 2, 2, 2), mode="replicate")[:, :, 2 + dy:2 + dy + H, 2 + dx:2 + dx + W]
        return img, ult + torch.randn_like(ult) * 15.0

    def evaluate(model, criterion):
        model.eval()
        total, preds = 0.0, []
        with torch.no_grad():
            for i in range(0, len(Yva), 256):
                idx = np.arange(i, min(i + 256, len(Yva)))
                img, ult = batch(Sva, Uva, idx)
                out = model(img, ult)
                total += criterion(out, torch.from_numpy(Yva[idx]).to(device)).item() * len(idx)
                preds.append(out.argmax(1).cpu().numpy())
        preds = np.concatenate(preds)
        return total / len(Yva), float((preds == Yva).mean()), preds

    cw = (len(Ytr) / (n_cls * np.maximum(ctr, 1))) ** P["class_weight_power"]
    wt = torch.tensor(cw, dtype=torch.float32, device=device)
    train_crit = nn.CrossEntropyLoss(weight=wt, label_smoothing=P["label_smoothing"], reduction="none")

    def weighted_loss(crit, cls_w, out, y_np, w_np):
        y = torch.from_numpy(y_np).to(device)
        sw = torch.from_numpy(w_np).to(device)
        per = crit(out, y)                                   # 행동 보정 가중치가 이미 곱해진 샘플별 손실
        denom = (cls_w[y] * sw).sum().clamp_min(1e-6)
        return (per * sw).sum() / denom
    eval_crit = nn.CrossEntropyLoss(weight=wt)
    model = DriveNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])

    report("phase", "학습 중")
    best = dict(loss=float("inf"), acc=0.0, epoch=0, state=None)
    history = []
    t_start = time.time()
    for epoch in range(1, P["epochs"] + 1):
        model.train()
        perm = np.random.permutation(len(Ytr))
        run = 0.0
        for i in range(0, len(perm), P["batch_size"]):
            if should_stop():
                raise TrainStopped()
            idx = np.sort(perm[i:i + P["batch_size"]])
            if len(idx) < 2:
                continue
            img, ult = batch(Str, Utr, idx)
            if P["augment"]:
                img, ult = augment(img, ult)
            loss = weighted_loss(train_crit, wt, model(img, ult), Ytr[idx], Wtr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            run += loss.item() * len(idx)
        vl, va, _ = evaluate(model, eval_crit)
        is_best = vl < best["loss"] - 1e-4
        if is_best:
            best = dict(loss=vl, acc=va, epoch=epoch,
                        state={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        row = dict(epoch=epoch, train_loss=round(run / len(Ytr), 4), val_loss=round(vl, 4), val_acc=round(va, 4), best=is_best)
        history.append(row)
        report("epoch", row)
        if epoch - best["epoch"] >= P["patience"]:
            report("log", f"검증 손실이 {P['patience']} 에폭 동안 나아지지 않아 멈춥니다.")
            break

    model.load_state_dict(best["state"])
    _, val_acc, pred = evaluate(model, eval_crit)
    confusion = np.zeros((n_cls, n_cls), dtype=int)
    for t, q in zip(Yva, pred):
        confusion[t, q] += 1
    majority = float(cva.max() / max(1, cva.sum()))

    # ----- (선택) 검증용까지 합친 전체 데이터로, 찾은 에폭 수만큼 처음부터 다시 학습 -----
    final_all = bool(P["final_all"]) and split_note == "by lap"
    if final_all:
        report("phase", "전체 데이터로 다시 학습 중")
        Sal, Ual, Yal = np.concatenate([Str, Sva]), np.concatenate([Utr, Uva]), np.concatenate([Ytr, Yva])
        Wal = np.concatenate([Wtr, Wva])
        call = np.bincount(Yal, minlength=n_cls)
        wt_all = torch.tensor((len(Yal) / (n_cls * np.maximum(call, 1))) ** P["class_weight_power"], dtype=torch.float32, device=device)
        crit_all = nn.CrossEntropyLoss(weight=wt_all, label_smoothing=P["label_smoothing"], reduction="none")
        np.random.seed(P["seed"])
        torch.manual_seed(P["seed"])
        model = DriveNet().to(device)
        opt = torch.optim.Adam(model.parameters(), lr=P["lr"], weight_decay=P["weight_decay"])
        n_final = int(best["epoch"])
        for ep in range(1, n_final + 1):
            model.train()
            perm = np.random.permutation(len(Yal))
            run = 0.0
            for i in range(0, len(perm), P["batch_size"]):
                if should_stop():
                    raise TrainStopped()
                idx = np.sort(perm[i:i + P["batch_size"]])
                if len(idx) < 2:
                    continue
                img, ult = batch(Sal, Ual, idx)
                if P["augment"]:
                    img, ult = augment(img, ult)
                loss = weighted_loss(crit_all, wt_all, model(img, ult), Yal[idx], Wal[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                run += loss.item() * len(idx)
            report("log", f"전체 데이터 재학습 {ep}/{n_final} 에폭 · 학습 손실 {run / len(Yal):.4f}")
        model.eval()
        report("log", f"전체 데이터(샘플 {len(Yal)}개, 바퀴 {len(train_laps) + len(val_laps)}개)로 다시 학습한 모델을 저장합니다. "
                      "위의 검증 정확도는 검증용을 빼고 학습한 첫 모델의 값입니다.")

    # ----- 내보내기 -----
    report("phase", "모델 저장 중")

    class ExportNet(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net = net

        def forward(self, image, ultrasonic=None):
            return torch.softmax(self.net(image, ultrasonic), dim=1)

    os.makedirs(out_dir, exist_ok=True)
    onnx_path = os.path.join(out_dir, "model.onnx")
    enet = ExportNet(model).cpu().eval()
    d_img = torch.zeros(1, STACK * 3, H, W, dtype=torch.float32)
    d_ult = torch.zeros(1, STACK, dtype=torch.float32)
    args = (d_img, d_ult) if use_ultra else (d_img,)
    kw = dict(input_names=["image", "ultrasonic"] if use_ultra else ["image"], output_names=["probs"], opset_version=12)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(enet, args, onnx_path, dynamo=False, **kw)
        except TypeError:
            torch.onnx.export(enet, args, onnx_path, **kw)
    onnx_check = "onnxruntime not installed - not verified"
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        n_chk, agree, mx = min(200, len(Yva)), 0, 0.0
        with torch.no_grad():
            for i in range(n_chk):
                img = FR[Sva[i:i + 1]].reshape(1, STACK * 3, H, W).astype(np.float32)
                ult = Uva[i:i + 1].astype(np.float32)
                feed = {"image": img, "ultrasonic": ult} if use_ultra else {"image": img}
                po = sess.run(["probs"], feed)[0][0]
                pt = enet(torch.from_numpy(img), torch.from_numpy(ult))[0].numpy()
                mx = max(mx, float(np.abs(po - pt).max()))
                agree += int(po.argmax() == pt.argmax())
        onnx_check = f"verified on {n_chk} samples: same action {agree}/{n_chk}, max prob diff {mx:.2e}"
        report("log", f"ONNX 확인: {n_chk}개 중 {agree}개에서 같은 행동")
    except ImportError:
        report("log", "[참고] onnxruntime이 없어 ONNX 파일을 검증하지 못했습니다.")

    info = {
        "name": name, "model_file": "model.onnx", "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "inputs": {"image": {"shape": [1, STACK * 3, H, W], "dtype": "float32", "range": "0-255 (not normalized)",
                             "layout": f"{STACK} most recent frames, oldest first; RGB; {W}x{H}",
                             "inside_model": f"crops top {CROP} rows, then normalizes"}},
        "output": {"name": "probs", "shape": [1, n_cls],
                   "classes": [{"index": i, "action_id": int(c), "name": ACTION_NAMES[c], "name_kr": ACTION_KR[c]}
                               for i, c in enumerate(classes)]},
        "must_match_when_driving": rec_config,
        "preprocessing": {"stack": STACK, "crop_top": CROP, "smooth_window": P["smooth_window"],
                          "label_shift": P["label_shift"], "post_stop_skip": P["post_stop_skip"],
                          "use_ultrasonic": use_ultra, "ultra_median": P["ultra_median"], "ultra_max_mm": P["ultra_max_mm"],
                          "image_mean_rgb": [round(float(v), 4) for v in MEAN],
                          "image_std_rgb": [round(float(v), 4) for v in STD]},
        "training": {"split": split_note, "final_model_trained_on_all_laps": final_all, "train_laps": [l["name"] for l in train_laps],
                     "val_laps": [l["name"] for l in val_laps], "train_samples": int(len(Ytr)), "val_samples": int(len(Yva)),
                     "train_class_counts": [int(v) for v in ctr], "val_class_counts": [int(v) for v in cva],
                     "class_weights": [round(float(v), 4) for v in cw], "epochs_run": len(history),
                     "best_epoch": best["epoch"], "val_loss": round(float(best["loss"]), 4),
                     "val_accuracy": round(float(val_acc), 4), "majority_baseline_accuracy": round(majority, 4),
                     "confusion_matrix_rows_true_cols_pred": confusion.tolist(), "history": history,
                     "seconds": round(time.time() - t_start, 1)},
        "studio_params": P,
        "skipped_files": [{"file": n, "reason": r} for n, r in skipped],
        "onnx_check": onnx_check,
    }
    if use_ultra:
        info["inputs"]["ultrasonic"] = {"shape": [1, STACK], "dtype": "float32", "unit": "mm",
                                        "cleaning": ["reading <= 0 -> previous valid reading",
                                                     f"median of the last {P['ultra_median']} cleaned readings"],
                                        "inside_model": f"clips to 0-{P['ultra_max_mm']} and divides by {P['ultra_max_mm']}"}
    with open(os.path.join(out_dir, "model.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    return dict(name=name, val_accuracy=round(float(val_acc), 4), majority=round(majority, 4),
                best_epoch=best["epoch"], classes=[ACTION_KR[c] for c in classes], confusion=confusion.tolist(),
                train_samples=int(len(Ytr)) + (int(len(Yva)) if final_all else 0), val_samples=int(len(Yva)), laps=len(laps), final_all=final_all,
                skipped=[[n, r] for n, r in skipped], seconds=round(time.time() - t_start, 1), config=rec_config)


# ======================================================================
#  화면 (HTML)
# ======================================================================
PAGE = r"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<title>Raspbot Studio</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#f4f5f7; --card:#fff; --line:#d9dde3; --text:#1c2430; --sub:#5d6978; --accent:#1f6feb; --ok:#1a7f37; --bad:#cf222e; --warn:#9a6700; }
  * { box-sizing: border-box; }
  body { margin:0; font-family:"Malgun Gothic","Apple SD Gothic Neo",system-ui,sans-serif; background:var(--bg); color:var(--text); font-size:14px; line-height:1.55; }
  header { background:#16202e; color:#fff; padding:12px 22px; display:flex; align-items:baseline; gap:14px; }
  header h1 { font-size:18px; margin:0; } header span { color:#a9b4c2; font-size:12px; }
  nav { display:flex; gap:4px; padding:0 18px; background:#16202e; }
  nav button { background:none; border:0; color:#a9b4c2; padding:10px 16px; font:inherit; cursor:pointer; border-bottom:3px solid transparent; }
  nav button.on { color:#fff; border-bottom-color:#58a6ff; }
  main { max-width:1060px; margin:18px auto; padding:0 18px 60px; }
  section { display:none; } section.on { display:block; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:8px; padding:16px 18px; margin-bottom:14px; }
  .card h2 { font-size:15px; margin:0 0 10px; }
  .sub { color:var(--sub); font-size:12.5px; }
  button.b { font:inherit; padding:8px 16px; border-radius:6px; border:1px solid var(--line); background:#fff; cursor:pointer; }
  button.b:hover { background:#f0f2f5; } button.b:disabled { opacity:.45; cursor:default; }
  button.pri { background:var(--accent); border-color:var(--accent); color:#fff; } button.pri:hover { background:#1a5fd0; }
  button.go { background:var(--ok); border-color:var(--ok); color:#fff; font-size:16px; padding:14px 26px; font-weight:700; }
  button.go:hover { background:#156c2e; } button.stop:hover { background:#a91b25; }
  button.stop { background:var(--bad); border-color:var(--bad); color:#fff; font-size:16px; padding:14px 34px; font-weight:700; }
  table { border-collapse:collapse; width:100%; } th,td { padding:6px 8px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }
  th { font-size:12.5px; color:var(--sub); font-weight:600; } td.n, th.n { text-align:right; font-variant-numeric:tabular-nums; }
  input[type=number], input[type=text], select { font:inherit; padding:5px 8px; border:1px solid var(--line); border-radius:5px; width:130px; background:#fff; }
  .grp { font-weight:700; margin:16px 0 4px; font-size:14px; } .grp:first-child { margin-top:0; }
  .row { display:grid; grid-template-columns:270px 150px 1fr; gap:10px; align-items:start; padding:7px 0; border-bottom:1px solid #eef0f3; }
  .row .help { color:var(--sub); font-size:12.5px; } .row.changed label { color:var(--accent); font-weight:700; }
  .msg { padding:9px 12px; border-radius:6px; margin:8px 0; } .msg.err { background:#ffebe9; color:var(--bad); } .msg.ok { background:#dafbe1; color:var(--ok); } .msg.warn { background:#fff8c5; color:var(--warn); }
  pre.log { background:#0f1722; color:#d6deea; padding:10px 12px; border-radius:6px; max-height:210px; overflow:auto; font-size:12px; margin:8px 0 0; white-space:pre-wrap; }
  canvas { width:100%; height:240px; border:1px solid var(--line); border-radius:6px; background:#fff; }
  .kpi { display:flex; gap:22px; flex-wrap:wrap; } .kpi div b { display:block; font-size:22px; } .kpi div span { color:var(--sub); font-size:12px; }
  .bar { height:14px; background:#e6e9ee; border-radius:7px; overflow:hidden; display:flex; } .bar i { display:block; height:100%; }
  .flex { display:flex; gap:10px; align-items:center; flex-wrap:wrap; }
  .pbar { height:22px; border-radius:5px; background:#e6e9ee; position:relative; overflow:hidden; margin:3px 0; }
  .pbar i { position:absolute; left:0; top:0; bottom:0; background:#9ec5fe; } .pbar span { position:relative; padding-left:8px; font-size:12.5px; line-height:22px; }
  .cm td, .cm th { text-align:center; } .cm td.d { background:#dafbe1; font-weight:700; }
  .legend span { display:inline-block; margin-right:14px; font-size:12.5px; } .legend i { display:inline-block; width:12px; height:3px; vertical-align:middle; margin-right:5px; }
</style>
</head>
<body>
<header><h1>Raspbot Studio</h1><span>npz 묶음 → 학습 → 로봇 주행 · 인터넷 없이 동작</span></header>
<nav>
  <button data-tab="data" class="on">① 데이터</button>
  <button data-tab="params">② 학습 설정</button>
  <button data-tab="train">③ 학습</button>
  <button data-tab="robot">④ 로봇 주행</button>
</nav>
<main>

<section id="tab-data" class="on">
  <div class="card">
    <h2>npz 묶음(zip) 올리기</h2>
    <div class="flex"><input type="file" id="zipfile" accept=".zip"><button class="b pri" id="btnUpload">올리기</button><span id="upState" class="sub"></span></div>
    <p class="sub">로봇의 laps 폴더를 zip으로 묶은 파일입니다. zip 안의 폴더 구조는 상관없고 .npz 파일만 읽습니다. 새로 올리면 그 묶음이 학습 대상이 됩니다.</p>
    <div id="upMsg"></div>
  </div>
  <div id="scanBox"></div>
</section>

<section id="tab-params">
  <div class="card">
    <div class="flex" style="justify-content:space-between"><h2 style="margin:0">학습 설정</h2>
      <div class="flex"><span class="sub">기본값과 다른 항목은 파란색으로 표시됩니다</span><button class="b" id="btnDefaults">기본값으로</button></div></div>
    <div id="paramForm" style="margin-top:12px"></div>
  </div>
</section>

<section id="tab-train">
  <div class="card">
    <div class="flex"><button class="b pri" id="btnTrain">학습 시작</button><button class="b" id="btnStopTrain" disabled>중단</button><span id="trainPhase" class="sub"></span></div>
    <div id="trainMsg"></div>
    <div class="legend" style="margin-top:10px"><span><i style="background:#1f6feb"></i>학습 손실</span><span><i style="background:#cf222e"></i>검증 손실</span><span><i style="background:#1a7f37"></i>검증 정확도 (오른쪽 축)</span></div>
    <canvas id="chart" width="1000" height="240"></canvas>
    <pre class="log" id="trainLog"></pre>
  </div>
  <div id="resultBox"></div>
  <div class="card"><h2>저장된 모델</h2><div id="modelList"></div></div>
</section>

<section id="tab-robot">
  <div class="card">
    <h2>로봇 연결</h2>
    <div class="flex">로봇 주소 <input type="text" id="addr" style="width:190px"><button class="b" id="btnConnect">연결 확인</button><span id="connState" class="sub"></span></div>
    <p class="sub">PC를 로봇과 같은 Wi-Fi에 연결하고, 로봇의 Jupyter Lab 터미널에서 <b>python3 raspbot_agent.py</b> 를 실행해 두어야 합니다. 주소는 로봇 Jupyter Lab 주소의 숫자 부분입니다 (예: 192.168.1.11).</p>
    <div id="robotMsg"></div>
  </div>
  <div class="card">
    <h2>주행</h2>
    <div class="flex" style="margin-bottom:10px">모델 <select id="modelSel" style="width:420px"></select></div>
    <table style="margin-bottom:12px">
      <tr><td style="width:250px">예측 평균 (주기)</td><td style="width:150px"><input type="number" id="d_prob_smooth" min="1" max="10" step="1"></td><td class="sub">최근 N번의 예측을 평균합니다. 1 = 평균 없음(가장 빠른 반응). 좌우로 떨면 2~3.</td></tr>
      <tr><td>최대 주행 시간 (초, 0 = 끔)</td><td><input type="number" id="d_max_run_s" min="0" max="600" step="5"></td><td class="sub">이 시간이 지나면 스스로 멈춥니다.</td></tr>
      <tr><td>정면 안전 정지 거리 (mm, 0 = 끔)</td><td><input type="number" id="d_safety_stop_mm" min="0" max="500" step="10"></td><td class="sub">초음파 거리가 이보다 가까우면 멈춥니다. 규칙 기반이 금지된 평가에서는 0으로 두세요.</td></tr>
      <tr><td>연결 끊김 정지 (초, 0 = 끔)</td><td><input type="number" id="d_heartbeat_s" min="0" max="10" step="0.5"></td><td class="sub">이 화면과의 통신이 이 시간 동안 끊기면 멈춥니다. 이 탭을 닫아도 멈춥니다.</td></tr>
    </table>
    <div class="flex"><button class="b go" id="btnRun">모델 올리고 주행 시작</button><button class="b stop" id="btnStop">정지 (Space)</button><button class="b" id="btnDeploy">모델만 올리기</button></div>
  </div>
  <div class="card">
    <h2>실시간 상태</h2>
    <div class="kpi"><div><b id="s_state">-</b><span>상태</span></div><div><b id="s_action">-</b><span>현재 행동</span></div><div><b id="s_dist">-</b><span>정면 거리</span></div><div><b id="s_time">-</b><span>주행 시간</span></div><div><b id="s_infer">-</b><span>추론 시간</span></div><div><b id="s_over">-</b><span>주기 지연</span></div></div>
    <div id="s_probs" style="margin-top:10px;max-width:520px"></div>
    <div id="s_model" class="sub" style="margin-top:8px"></div>
    <div id="s_summary" style="margin-top:6px"></div>
    <pre class="log" id="robotLog"></pre>
  </div>
</section>

</main>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const COLORS = ["#1f6feb", "#d4a72c", "#1a7f37", "#8c959f", "#8250df", "#1b9aaa", "#cf222e"];
let S = null, params = {}, connected = false, pollTimer = null, robotBusy = false;

async function api(path, body, raw) {
  const opt = body === undefined ? {} : {method: "POST", body: raw ? body : JSON.stringify(body), headers: raw ? {} : {"Content-Type": "application/json"}};
  const r = await fetch(path, opt);
  const j = await r.json();
  if (!r.ok) throw new Error(j.error || ("HTTP " + r.status));
  return j;
}
function msg(el, kind, text) { $(el).innerHTML = text ? '<div class="msg ' + kind + '">' + esc(text) + "</div>" : ""; }

document.querySelectorAll("nav button").forEach((b) => b.onclick = () => {
  document.querySelectorAll("nav button").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll("section").forEach((s) => s.classList.toggle("on", s.id === "tab-" + b.dataset.tab));
});

// ---------------- 데이터 ----------------
function renderScan(scan) {
  if (!scan) { $("scanBox").innerHTML = '<div class="card sub">아직 올린 데이터가 없습니다.</div>'; return; }
  const names = scan.action_names;
  let h = "";
  scan.groups.forEach((g, gi) => {
    const tot = g.counts.reduce((a, b) => a + b, 0) || 1, c = g.config;
    h += '<div class="card"><h2>' + (gi === 0 ? "학습에 쓰이는 묶음" : "설정이 달라 쓰이지 않는 묶음") + " — 바퀴 " + g.laps + "개, " + g.ticks + "주기 (" + g.seconds + "초)</h2>";
    h += '<div class="sub">주기 ' + c.control_hz + "Hz · 카메라 좌우 " + c.camera_pan + " / 상하 " + c.camera_tilt + " · 전진 " + c.speed_forward + " · 회전 " + c.turn_inner + " / " + c.turn_outer
       + (c.arc_outer != null ? " · 완만한 회전 " + c.arc_inner + " / " + c.arc_outer : "") + (c.speed_reverse != null ? " · 후진 " + c.speed_reverse : "") + "</div>";
    h += '<div class="bar" style="margin:10px 0 6px">' + g.counts.map((n, i) => n ? '<i style="width:' + (n * 100 / tot) + "%;background:" + COLORS[i] + '" title="' + names[i] + '"></i>' : "").join("") + "</div>";
    h += "<table><tr>" + names.map((n, i) => g.counts[i] ? '<th class="n"><span style="color:' + COLORS[i] + '">■</span> ' + n + "</th>" : "").join("") + "</tr><tr>"
       + g.counts.map((n) => n ? '<td class="n">' + n + " (" + (n * 100 / tot).toFixed(1) + "%)</td>" : "").join("") + "</tr></table>";
    h += '<div class="sub" style="margin-top:8px">바퀴당 중간 정지: 중간값 ' + g.stop_median + "주기 · 상위 10% " + g.stop_p90.toFixed(0) + "주기" + (g.no_ultra ? " · 초음파 값이 없는 파일 " + g.no_ultra + "개" : "") + "</div>";
    const stopPct = g.counts[3] * 100 / tot, flr = g.counts[0] + g.counts[1] + g.counts[2], other = g.counts[4] + g.counts[5] + g.counts[6];
    if (gi === 0) {
      if (other > 0) h += '<div class="msg warn">전진 · 좌 · 우가 아닌 행동(완만한 회전, 후진)이 ' + other + "개 있습니다. 설정의 '학습할 행동'이 '전진 · 좌회전 · 우회전만'이면 이 샘플은 학습에서 빠집니다.</div>";
      if (g.counts[1] * 100 / (flr || 1) < 2) h += '<div class="msg warn">우회전이 ' + (g.counts[1] * 100 / (flr || 1)).toFixed(1) + "%뿐입니다. 왼쪽으로 지나치게 돌았을 때 되돌리는 방법을 모델이 배우기 어렵습니다.</div>";
      if (stopPct > 10) h += '<div class="msg warn">정지가 ' + stopPct.toFixed(1) + "%입니다. 시범은 멈췄다 가는데 자율주행은 멈추지 않아 움직임이 달라집니다.</div>";
    }
    h += "</div>";
  });
  if (scan.skipped.length) h += '<div class="card"><h2>읽지 못한 파일 ' + scan.skipped.length + "개</h2><table>" + scan.skipped.map((s) => "<tr><td>" + esc(s[0]) + '</td><td class="sub">' + esc(s[1]) + "</td></tr>").join("") + "</table></div>";
  $("scanBox").innerHTML = h;
}
$("btnUpload").onclick = async () => {
  const f = $("zipfile").files[0];
  if (!f) { msg("upMsg", "err", "zip 파일을 고르세요."); return; }
  $("btnUpload").disabled = true; $("upState").textContent = "올리는 중 (" + (f.size / 1e6).toFixed(1) + "MB)…"; msg("upMsg");
  try { const scan = await api("/api/upload", f, true); S.scan = scan; renderScan(scan); msg("upMsg", "ok", "파일 " + scan.files + "개를 읽었습니다."); }
  catch (e) { msg("upMsg", "err", e.message); }
  $("btnUpload").disabled = false; $("upState").textContent = "";
};

// ---------------- 설정 ----------------
function renderParams() {
  let h = "", grp = "";
  S.schema.forEach(([key, group, label, kind, def, rng, help]) => {
    if (group !== grp) { h += '<div class="grp">' + group + "</div>"; grp = group; }
    let inp;
    if (kind === "bool") inp = '<input type="checkbox" data-k="' + key + '"' + (params[key] ? " checked" : "") + ">";
    else if (kind === "choice") inp = '<select data-k="' + key + '" style="width:230px">' + rng.map((o) => '<option value="' + o[0] + '"' + (params[key] === o[0] ? " selected" : "") + ">" + o[1] + "</option>").join("") + "</select>";
    else inp = '<input type="number" data-k="' + key + '" value="' + params[key] + '" min="' + rng[0] + '" max="' + rng[1] + '" step="' + rng[2] + '">';
    const changed = params[key] !== def;
    h += '<div class="row' + (changed ? " changed" : "") + '" id="row_' + key + '"><label>' + label + "</label><div>" + inp + '</div><div class="help">' + esc(help) + (kind !== "choice" && kind !== "bool" ? " <span>(기본 " + def + ")</span>" : "") + "</div></div>";
  });
  $("paramForm").innerHTML = h;
  $("paramForm").querySelectorAll("[data-k]").forEach((el) => el.onchange = () => {
    const k = el.dataset.k, sc = S.schema.find((s) => s[0] === k);
    params[k] = sc[3] === "bool" ? el.checked : sc[3] === "choice" ? el.value : Number(el.value);
    $("row_" + k).classList.toggle("changed", params[k] !== sc[4]);
  });
}
$("btnDefaults").onclick = () => { params = Object.assign({}, S.defaults); renderParams(); };

// ---------------- 학습 ----------------
function drawChart(hist) {
  const c = $("chart"), g = c.getContext("2d"), W = c.width, H = c.height, L = 46, R = 46, T = 12, B = 24;
  g.clearRect(0, 0, W, H); g.font = "11px sans-serif"; g.fillStyle = "#5d6978"; g.strokeStyle = "#e6e9ee"; g.lineWidth = 1;
  if (!hist.length) { g.fillText("학습을 시작하면 에폭마다 손실과 정확도가 그려집니다.", L, H / 2); return; }
  const losses = hist.flatMap((r) => [r.train_loss, r.val_loss]), lo = Math.min(...losses), hi = Math.max(...losses), pad = (hi - lo) * 0.1 || 0.1;
  const y0 = lo - pad, y1 = hi + pad, n = Math.max(hist.length, 2);
  const X = (i) => L + (W - L - R) * i / (n - 1), Y = (v) => T + (H - T - B) * (1 - (v - y0) / (y1 - y0)), YA = (a) => T + (H - T - B) * (1 - a);
  for (let k = 0; k <= 4; k++) { const y = T + (H - T - B) * k / 4; g.beginPath(); g.moveTo(L, y); g.lineTo(W - R, y); g.stroke();
    g.textAlign = "right"; g.fillText((y1 - (y1 - y0) * k / 4).toFixed(2), L - 6, y + 4); g.textAlign = "left"; g.fillText((100 - 25 * k) + "%", W - R + 6, y + 4); }
  g.textAlign = "center"; const step = Math.ceil(hist.length / 12);
  hist.forEach((r, i) => { if (i % step === 0 || i === hist.length - 1) g.fillText(r.epoch, X(i), H - 7); });
  const line = (f, col) => { g.strokeStyle = col; g.lineWidth = 2; g.beginPath(); hist.forEach((r, i) => i ? g.lineTo(X(i), f(r)) : g.moveTo(X(i), f(r))); g.stroke(); };
  line((r) => Y(r.train_loss), "#1f6feb"); line((r) => Y(r.val_loss), "#cf222e"); line((r) => YA(r.val_acc), "#1a7f37");
  let bi = -1; hist.forEach((r, i) => { if (r.best) bi = i; });
  if (bi >= 0) { g.fillStyle = "#cf222e"; g.beginPath(); g.arc(X(bi), Y(hist[bi].val_loss), 4.5, 0, 7); g.fill(); }
}
function renderResult(r) {
  if (!r) { $("resultBox").innerHTML = ""; return; }
  const gain = (r.val_accuracy - r.majority) * 100;
  let h = '<div class="card"><h2>결과 — ' + esc(r.name) + '</h2><div class="kpi"><div><b>' + (r.val_accuracy * 100).toFixed(1) + "%</b><span>검증 정확도</span></div><div><b>" + (r.majority * 100).toFixed(1)
    + "%</b><span>한 가지 행동만 찍을 때</span></div><div><b>" + r.best_epoch + "</b><span>최고 에폭</span></div><div><b>" + r.laps + "</b><span>사용한 바퀴</span></div><div><b>" + r.train_samples + "</b><span>학습 샘플</span></div><div><b>" + r.seconds + "초</b><span>걸린 시간</span></div></div>";
  if (r.final_all) h += '<div class="msg ok">저장된 모델은 검증용까지 합친 모든 바퀴로 다시 학습한 것입니다. 위의 정확도와 아래 혼동 행렬은 검증용을 빼고 학습한 첫 모델의 값입니다.</div>';
  if (gain < 5) h += '<div class="msg warn">한 가지 행동만 찍는 것과 차이가 ' + gain.toFixed(1) + "%p뿐입니다. 모델이 거의 배우지 못했습니다.</div>";
  if (r.val_accuracy > 0.95) h += '<div class="msg warn">정확도가 95%를 넘습니다. 바퀴 수가 적거나 서로 너무 비슷하면 이렇게 나옵니다. 실제 주행으로 확인하세요.</div>';
  h += '<p class="sub" style="margin:12px 0 4px">혼동 행렬 — 행은 사람이 한 행동, 열은 모델의 예측입니다. 대각선(초록)이 맞힌 것입니다.</p><table class="cm" style="width:auto"><tr><th></th>' + r.classes.map((c) => "<th>" + c + "</th>").join("") + "<th>맞힌 비율</th></tr>";
  r.confusion.forEach((row, i) => { const t = row.reduce((a, b) => a + b, 0) || 1; h += "<tr><th>" + r.classes[i] + "</th>" + row.map((v, j) => '<td class="' + (i === j ? "d" : "") + '">' + v + "</td>").join("") + "<td>" + (row[i] * 100 / t).toFixed(0) + "%</td></tr>"; });
  h += "</table>";
  if (r.skipped.length) h += '<p class="sub" style="margin-top:10px">제외한 파일 ' + r.skipped.length + "개: " + r.skipped.slice(0, 8).map((s) => esc(s[0]) + " (" + esc(s[1]) + ")").join(", ") + (r.skipped.length > 8 ? " …" : "") + "</p>";
  h += '<p class="sub">이 숫자는 사람의 키 입력을 얼마나 따라 하는지일 뿐, 실제 주행에서 부딪히지 않는다는 뜻은 아닙니다.</p></div>';
  $("resultBox").innerHTML = h;
}
function renderModels(models) {
  if (!models) return;
  S.models = models;
  $("modelList").innerHTML = models.length ? "<table><tr><th>이름</th><th>만든 시각</th><th>출력</th><th class='n'>검증 정확도</th><th class='n'>전진 속도</th><th class='n'>라벨 당김</th><th>초음파</th><th>파일</th></tr>"
    + models.map((m) => "<tr><td>" + esc(m.name) + "</td><td>" + esc(m.created || "") + "</td><td>" + m.classes.join(" · ") + '</td><td class="n">' + (m.val_accuracy * 100).toFixed(1) + '%</td><td class="n">' + m.speed + '</td><td class="n">' + m.label_shift + "</td><td>" + (m.ultrasonic ? "사용" : "-")
      + '</td><td><a href="/api/model/' + m.name + '/model.onnx">onnx</a> · <a href="/api/model/' + m.name + '/model.json">json</a></td></tr>').join("") + "</table>" : '<span class="sub">아직 없습니다.</span>';
  const sel = $("modelSel"), cur = sel.value;
  sel.innerHTML = models.map((m) => '<option value="' + m.name + '">' + m.name + " — " + m.classes.join("·") + " · 정확도 " + (m.val_accuracy * 100).toFixed(1) + "% · 속도 " + m.speed + "</option>").join("");
  if (models.some((m) => m.name === cur)) sel.value = cur;
}
let trainTimer = null, lastTrainState = "";
async function pollTrain() {
  let p; try { p = await api("/api/progress"); } catch (e) { return; }
  const running = p.state === "running";
  $("btnTrain").disabled = running; $("btnStopTrain").disabled = !running;
  const last = p.history[p.history.length - 1];
  $("trainPhase").textContent = p.state === "idle" ? "" : p.phase + (running && p.seconds != null ? " · " + p.seconds + "초" : "") + (last ? " · 에폭 " + last.epoch + " · 검증 정확도 " + (last.val_acc * 100).toFixed(1) + "%" : "");
  drawChart(p.history);
  const lines = p.logs.concat(p.history.map((r) => "에폭 " + String(r.epoch).padStart(3) + "  학습 손실 " + r.train_loss.toFixed(4) + "  검증 손실 " + r.val_loss.toFixed(4) + "  검증 정확도 " + (r.val_acc * 100).toFixed(1) + "%" + (r.best ? "  ← 최고" : "")));
  const lg = $("trainLog"); lg.textContent = lines.join("\n"); if (running) lg.scrollTop = lg.scrollHeight;
  msg("trainMsg", "err", p.state === "error" ? p.error : "");
  if (p.state !== lastTrainState) { renderResult(p.state === "done" ? p.result : null); if (p.models) { renderModels(p.models); if (p.state === "done" && p.result) $("modelSel").value = p.result.name; } lastTrainState = p.state; }
  if (!running && trainTimer) { clearInterval(trainTimer); trainTimer = null; }
}
$("btnTrain").onclick = async () => {
  msg("trainMsg");
  try { await api("/api/train", {params}); lastTrainState = ""; if (!trainTimer) trainTimer = setInterval(pollTrain, 600); pollTrain(); }
  catch (e) { msg("trainMsg", "err", e.message); }
};
$("btnStopTrain").onclick = () => api("/api/stop_train", {});

// ---------------- 로봇 ----------------
const DKEYS = ["prob_smooth", "max_run_s", "safety_stop_mm", "heartbeat_s"];
function driveOpts() { const o = {}; DKEYS.forEach((k) => o[k] = Number($("d_" + k).value)); return o; }
function showStatus(st) {
  $("s_state").textContent = st.driving ? "주행 중" : (st.has_model ? "대기" : "모델 없음"); $("s_state").style.color = st.driving ? "#1a7f37" : "";
  $("s_action").textContent = st.action; $("s_dist").textContent = st.distance >= 0 ? st.distance + "mm" : "-";
  $("s_time").textContent = st.driving ? st.elapsed + "초" : "-"; $("s_infer").textContent = st.driving ? st.infer_ms + "ms" : "-"; $("s_over").textContent = st.overruns + "회";
  $("s_probs").innerHTML = st.probs ? st.probs.map(([n, p]) => '<div class="pbar"><i style="width:' + (p * 100) + '%"></i><span>' + n + " " + (p * 100).toFixed(0) + "%</span></div>").join("") : "";
  $("s_model").textContent = st.has_model ? "로봇에 올라가 있는 모델: " + st.model + " (" + st.classes.join(" · ") + ")" + (st.camera_ok ? "" : " — 카메라 영상 없음") : "";
  $("s_summary").innerHTML = !st.driving && st.summary ? '<div class="msg ' + (st.end_reason.indexOf("PC에서") === 0 ? "ok" : "warn") + '">마지막 주행 — ' + esc(st.end_reason) + ": " + esc(st.summary) + "</div>" : "";
  $("robotLog").textContent = st.logs.join("\n");
}
async function pollRobot() {
  if (robotBusy) return; robotBusy = true;
  try { showStatus(await api("/api/robot", {op: "status", addr: $("addr").value})); $("connState").textContent = "연결됨"; $("connState").style.color = "#1a7f37"; }
  catch (e) { $("connState").textContent = "연결 끊김"; $("connState").style.color = "#cf222e"; }
  robotBusy = false;
}
function startPolling() { if (!pollTimer) pollTimer = setInterval(pollRobot, 300); }
$("btnConnect").onclick = async () => {
  msg("robotMsg"); $("connState").textContent = "확인 중…"; $("connState").style.color = "";
  try { showStatus(await api("/api/robot", {op: "status", addr: $("addr").value})); connected = true; $("connState").textContent = "연결됨"; $("connState").style.color = "#1a7f37"; startPolling(); }
  catch (e) { $("connState").textContent = ""; msg("robotMsg", "err", e.message); }
};
async function robotCmd(op) {
  msg("robotMsg");
  if (op !== "stop" && !$("modelSel").value) { msg("robotMsg", "err", "먼저 ③ 학습에서 모델을 만드세요."); return; }
  try { showStatus(await api("/api/robot", {op, addr: $("addr").value, model: $("modelSel").value, opts: driveOpts()})); connected = true; startPolling();
        if (op === "deploy") msg("robotMsg", "ok", "모델을 로봇에 올렸습니다."); }
  catch (e) { msg("robotMsg", "err", e.message); }
}
$("btnRun").onclick = () => robotCmd("deploy_run");
$("btnDeploy").onclick = () => robotCmd("deploy");
$("btnStop").onclick = () => robotCmd("stop");
document.addEventListener("keydown", (e) => {
  if ((e.code === "Space" || e.code === "Escape") && $("tab-robot").classList.contains("on") && !["INPUT", "SELECT"].includes(document.activeElement.tagName)) { e.preventDefault(); robotCmd("stop"); }
});

// ---------------- 시작 ----------------
(async () => {
  S = await api("/api/state");
  params = Object.assign({}, S.params);
  renderScan(S.scan); renderParams(); renderModels(S.models); drawChart([]);
  $("addr").value = S.robot_addr; DKEYS.forEach((k) => $("d_" + k).value = S.drive[k]);
  const p = await api("/api/progress"); if (p.state !== "idle") { if (p.state === "running") trainTimer = setInterval(pollTrain, 600); pollTrain(); }
})();
</script>
</body>
</html>
"""


# ======================================================================
#  서버
# ======================================================================
DRIVE_DEFAULTS = dict(prob_smooth=1, max_run_s=60, safety_stop_mm=0, heartbeat_s=1.5)
LOCK = threading.RLock()
APP = dict(dataset=None, scan=None, params=dict(DEFAULTS), robot_addr="192.168.1.11", drive=dict(DRIVE_DEFAULTS))
TRAIN = dict(state="idle", phase="", history=[], logs=[], result=None, error=None, name=None, stop=False, t0=0.0)
SETTINGS_FILE = os.path.join(WORK, "settings.json")


def save_settings():
    os.makedirs(WORK, exist_ok=True)
    with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
        json.dump({k: APP[k] for k in ("dataset", "params", "robot_addr", "drive")}, f, ensure_ascii=False, indent=1)


def load_settings():
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            s = json.load(f)
    except Exception:
        return
    APP["params"] = clean_params(s.get("params"))
    APP["robot_addr"] = str(s.get("robot_addr") or APP["robot_addr"])
    APP["drive"].update({k: float(v) for k, v in (s.get("drive") or {}).items() if k in DRIVE_DEFAULTS})
    d = s.get("dataset")
    if d and os.path.isdir(d):
        APP["dataset"] = d
        try:
            APP["scan"] = scan_dataset(d)
        except Exception:
            APP["dataset"] = None


def list_models():
    out = []
    for p in sorted(glob.glob(os.path.join(WORK, "models", "*", "model.json")), reverse=True):
        try:
            with open(p, encoding="utf-8") as f:
                i = json.load(f)
            t, r = i["training"], i["must_match_when_driving"]
            out.append(dict(name=os.path.basename(os.path.dirname(p)), created=i.get("created"),
                            val_accuracy=t.get("val_accuracy"), majority=t.get("majority_baseline_accuracy"),
                            classes=[c["name_kr"] for c in i["output"]["classes"]], samples=t.get("train_samples"),
                            speed=r.get("speed_forward"), hz=r.get("control_hz"),
                            label_shift=i["preprocessing"].get("label_shift"),
                            ultrasonic=i["preprocessing"].get("use_ultrasonic")))
        except Exception:
            pass
    return out


def handle_upload(stream, length):
    os.makedirs(WORK, exist_ok=True)
    tmp = os.path.join(WORK, "upload.tmp")
    with open(tmp, "wb") as f:
        left = length
        while left > 0:
            chunk = stream.read(min(1 << 20, left))
            if not chunk:
                break
            f.write(chunk)
            left -= len(chunk)
    folder = os.path.join(WORK, "datasets", time.strftime("%m%d_%H%M%S"))
    os.makedirs(folder, exist_ok=True)
    n = 0
    try:
        with zipfile.ZipFile(tmp) as z:
            for m in z.infolist():
                base = os.path.basename(m.filename.replace("\\", "/"))
                if m.is_dir() or not base.lower().endswith(".npz") or base.startswith("."):
                    continue
                with z.open(m) as src, open(os.path.join(folder, base), "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
    except zipfile.BadZipFile:
        shutil.rmtree(folder, ignore_errors=True)
        raise RuntimeError("zip 파일을 열 수 없습니다.")
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    if n == 0:
        shutil.rmtree(folder, ignore_errors=True)
        raise RuntimeError("zip 안에 .npz 파일이 없습니다.")
    scan = scan_dataset(folder)
    with LOCK:
        APP["dataset"], APP["scan"] = folder, scan
        save_settings()
    return scan


def start_training(params):
    with LOCK:
        if TRAIN["state"] == "running":
            raise RuntimeError("이미 학습 중입니다.")
        if not APP["dataset"]:
            raise RuntimeError("먼저 데이터를 올리세요.")
        P = clean_params(params)
        APP["params"] = P
        save_settings()
        name = time.strftime("m%m%d_%H%M%S")
        TRAIN.update(state="running", phase="준비 중", history=[], logs=[], result=None, error=None, name=name,
                     stop=False, t0=time.time())
        folder = APP["dataset"]

    def report(kind, payload):
        with LOCK:
            if kind == "epoch":
                TRAIN["history"].append(payload)
            elif kind == "phase":
                TRAIN["phase"] = payload
            else:
                TRAIN["logs"].append(payload)

    def work():
        out_dir = os.path.join(WORK, "models", name)
        try:
            result = train_model(folder, out_dir, P, name, report, lambda: TRAIN["stop"])
            with LOCK:
                TRAIN.update(state="done", phase="완료", result=result)
        except TrainStopped:
            shutil.rmtree(out_dir, ignore_errors=True)
            with LOCK:
                TRAIN.update(state="stopped", phase="중단됨")
        except ImportError as e:
            with LOCK:
                TRAIN.update(state="error", phase="오류", error=f"필요한 패키지가 없습니다: {e}.  Anaconda Prompt에서 'pip install torch onnx' 를 실행하세요.")
        except Exception as e:
            shutil.rmtree(out_dir, ignore_errors=True)
            with LOCK:
                TRAIN.update(state="error", phase="오류", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=work, daemon=True).start()
    return name


def robot_call(addr, path, payload=None, timeout=2.5):
    addr = (addr or "").strip().replace("http://", "").strip("/")
    if not addr:
        raise RuntimeError("로봇 주소를 입력하세요.")
    if ":" not in addr:
        addr = f"{addr}:{AGENT_PORT}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(f"http://{addr}{path}", data=data, method="POST" if data is not None else "GET",
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))      # 프록시를 거치지 않고 바로 연결
    try:
        with opener.open(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode("utf-8")).get("error")
        except Exception:
            msg = None
        raise RuntimeError(msg or f"로봇이 요청을 거절했습니다 (HTTP {e.code})")
    except Exception as e:
        raise RuntimeError(f"로봇에 연결할 수 없습니다 ({addr}). 로봇의 Wi-Fi에 연결되어 있는지, 로봇에서 raspbot_agent.py가 "
                           f"실행 중인지 확인하세요. [{type(e).__name__}]")


def robot_op(d):
    op, addr = d.get("op"), d.get("addr") or APP["robot_addr"]
    if op == "status":
        return robot_call(addr, "/status", timeout=1.5)
    if op == "stop":
        return robot_call(addr, "/stop", {})
    if op in ("deploy", "deploy_run"):
        name = os.path.basename(str(d.get("model") or ""))
        folder = os.path.join(WORK, "models", name)
        if not name or not os.path.isfile(os.path.join(folder, "model.onnx")):
            raise RuntimeError("모델을 고르세요.")
        with open(os.path.join(folder, "model.json"), encoding="utf-8") as f:
            info = json.load(f)
        with open(os.path.join(folder, "model.onnx"), "rb") as f:
            b64 = base64.b64encode(f.read()).decode("ascii")
        opts = dict(DRIVE_DEFAULTS)
        opts.update({k: float(v) for k, v in (d.get("opts") or {}).items() if k in DRIVE_DEFAULTS})
        with LOCK:
            APP["robot_addr"], APP["drive"] = addr, opts
            save_settings()
        st = robot_call(addr, "/model", dict(info=info, onnx_b64=b64), timeout=10)
        if op == "deploy_run":
            time.sleep(0.4)                       # 카메라 각도가 자리 잡고 새 프레임이 쌓일 시간
            st = robot_call(addr, "/start", opts)
        return st
    raise RuntimeError("알 수 없는 명령")


class Handler(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(n).decode("utf-8")) if n else {}

    def do_GET(self):
        path = self.path.split("?")[0]
        if path == "/":
            body = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/state":
            with LOCK:
                self._json(200, dict(schema=SCHEMA, defaults=DEFAULTS, params=APP["params"], scan=APP["scan"],
                                     robot_addr=APP["robot_addr"], drive=APP["drive"], models=list_models(),
                                     work=WORK))
        elif path == "/api/progress":
            with LOCK:
                self._json(200, dict(state=TRAIN["state"], phase=TRAIN["phase"], history=TRAIN["history"],
                                     logs=TRAIN["logs"], result=TRAIN["result"], error=TRAIN["error"], name=TRAIN["name"],
                                     seconds=round(time.time() - TRAIN["t0"], 1) if TRAIN["state"] == "running" else None,
                                     models=list_models() if TRAIN["state"] != "running" else None))
        elif path.startswith("/api/model/"):
            parts = path.split("/")
            name, fname = os.path.basename(parts[3]), os.path.basename(parts[4]) if len(parts) > 4 else ""
            fp = os.path.join(WORK, "models", name, fname)
            if fname not in ("model.onnx", "model.json") or not os.path.isfile(fp):
                self._json(404, dict(error="not found"))
                return
            with open(fp, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._json(404, dict(error="not found"))

    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            if path == "/api/upload":
                self._json(200, handle_upload(self.rfile, int(self.headers.get("Content-Length") or 0)))
            elif path == "/api/train":
                self._json(200, dict(name=start_training(self._body().get("params"))))
            elif path == "/api/stop_train":
                TRAIN["stop"] = True
                self._json(200, dict(ok=True))
            elif path == "/api/robot":
                self._json(200, robot_op(self._body()))
            else:
                self._json(404, dict(error="not found"))
        except Exception as e:
            self._json(400, dict(error=str(e)))

    def log_message(self, fmt, *args):
        pass


def main():
    os.makedirs(WORK, exist_ok=True)
    load_settings()
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        print(f"포트 {PORT}을 열 수 없습니다. 이미 실행 중이라면 브라우저에서 http://127.0.0.1:{PORT} 을 여세요.")
        webbrowser.open(f"http://127.0.0.1:{PORT}")
        return
    url = f"http://127.0.0.1:{PORT}"
    print(f"Raspbot Studio 실행 중: {url}\n데이터와 모델 저장 위치: {WORK}\n종료: 이 창에서 Ctrl+C")
    if "--no-browser" not in sys.argv:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
