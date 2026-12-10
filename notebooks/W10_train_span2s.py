# coding: utf-8
"""
2초 기억 모델 학습: 같은 LeNet·같은 입력 크기(10장 = 30채널)에, 연속 10장 대신 '2초에 걸쳐 간격을 벌린 10장'을 넣음.

    span2s  : 0, 1, 2, 4, 7, 11, 17, 26, 39, 60 스텝 전 (30Hz → 최근은 촘촘히(움직임), 멀수록 듬성듬성, 가장 먼 장 = 2.0초 전)
    dense10 : 0~9 스텝 전 (지금 stack10 과 같은 연속 10장 = 0.3초) ← 같은 파이프라인의 비교 기준

팀원 피드백(회전할 때 왼쪽 벽 정보는 ~2초 전 기억이 필요)을 모델 구조 변경(LSTM/GRU) 없이 시험하는 첫 단계.
ONNX 입력 모양은 stack10 과 같고, 어느 프레임을 넣을지만 모델 .json 의 frame_offsets 로 주행 스크립트에 알림
(→ drive/drive_policy_1207_2s.py. 예전 주행 스크립트는 frame_offsets 를 모르므로 .json 의 stack 을 기록 창 길이(61)로
 적어 채널 수 검사에서 바로 멈추게 함 = 잘못 쌓아 달리는 일 방지).

W10_compare_hyperparameters.ipynb 와 같은 것
    데이터 laps/ (30Hz), 검증 바퀴 = analysis/hyperparameter_comparison_mirrored_val_stack10/split.json 그대로
    LeNet-5, 밝기·대비·노이즈·±2px 증강, 좌우 반전 0.5(라벨 좌↔우), 반전 기대빈도 기준 클래스 가중치(상한 5)
    정지 샘플 제외(DROP_STOP), 같은 화면 샘플 제외, 'longer' 설정(lr 3e-4, 80 에폭), 시드 0·1·2
    점수 = 원본+반전 검증의 전진·우회전·좌회전 재현율 평균 (val_bacc)
다른 것
    시간 축에서 정지(S) 프레임을 지움 (출발 전 서 있는 프레임만 남김). 사람은 키를 떼며 멈췄다 가지만 자율주행은
    멈추지 않으므로 '2초 전' = 움직인 2초 전이 되게 함. 바퀴 앞부분처럼 이력이 모자라면 가장 오래된(출발 전 서 있는)
    화면으로 채움 = 주행 스크립트가 Enter 전 서 있는 화면으로 이력을 채우는 것과 같음.

실행 (저장소 루트에서):  python notebooks/W10_train_span2s.py            # 학습 + 비교 + 내보내기
                          python notebooks/W10_train_span2s.py --export   # 저장된 결과에서 내보내기만
결과: analysis/span2s_comparison/results.json (체크포인트 .pt 는 .gitignore), model/w10_policy_span2s_*.onnx/.json
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

# ===================== 설정 =====================
OFFSETS = {
    "dense10": list(range(9, -1, -1)),
    "span2s": [60, 39, 26, 17, 11, 7, 4, 2, 1, 0],
}
EXPORT_CONFIG = "span2s"
SPLIT_JSON = Path("analysis/hyperparameter_comparison_mirrored_val_stack10/split.json")
OUTPUT_DIR = Path("analysis/span2s_comparison")
EXPERIMENT = {"name": "longer", "lr": 3e-4, "epochs": 80, "scheduler": "constant"}
TRAIN_SEEDS = (0, 1, 2)
BATCH = 64
FLIP_PROB = 0.5
AUGMENT = True
CLASS_W_MAX = 5.0
DROP_STOP = True
CPU_THREADS = 4

FWD, RIGHT, LEFT, STOP = 0, 1, 2, 3
ACTION_NAMES = ["FWD", "RIGHT", "LEFT", "STOP"]
NUM_ACTIONS = 4
IMG = 32
N_FRAMES = 10
for k, v in OFFSETS.items():
    assert len(v) == N_FRAMES and v == sorted(v, reverse=True) and v[-1] == 0, k


# ===================== 데이터 =====================
def load_lap(path):
    with np.load(path) as d:
        lap = dict(name=str(path), frames=d["frames"].astype(np.uint8), actions=d["actions"].astype(np.int64),
                   config=json.loads(str(d["config"])))
    a = lap["actions"]
    moving = np.flatnonzero(a != STOP)
    keep = np.zeros(len(a), bool)
    keep[:moving[0]] = True                         # 출발 전 서 있는 화면 (이력 채우기용)
    keep[moving] = True                             # 움직인 프레임만 이어 붙임 (중간 정지 S 프레임 삭제)
    f, a = lap["frames"][keep], a[keep]
    start = int(moving[0])                          # 압축 뒤에도 출발 전 프레임 수는 같음
    use = np.zeros(len(a), bool)
    use[start:] = True                              # 학습 샘플 = 움직인 시점만
    diff = np.abs(f[1:].astype(np.int16) - f[:-1].astype(np.int16)).reshape(len(f) - 1, -1).mean(1)
    dup = np.r_[False, diff < 0.5]                  # 최신 화면이 바로 앞과 같음 (카메라 늦게 들어옴) → 샘플에서 뺌
    use &= ~dup
    if DROP_STOP:
        use &= a != STOP
    lap.update(frames=f, actions=a, use=use, raw_n=int(len(keep)), kept_n=int(keep.sum()))
    return lap


def build_samples(lap, offsets):
    idx = np.flatnonzero(lap["use"])
    if not len(idx):
        return np.zeros((0, N_FRAMES, 3, IMG, IMG), np.uint8), np.zeros(0, np.int64)
    src = np.clip(idx[:, None] - np.asarray(offsets)[None, :], 0, None)   # (M, 10) 오래된 → 최신, 모자라면 0번(서 있는 화면)
    return lap["frames"][src], lap["actions"][idx]


# ===================== 모델·학습 (W10_compare_hyperparameters.ipynb 와 동일) =====================
class MyLeNet(nn.Module):
    def __init__(self, in_channels=N_FRAMES * 3, num_classes=NUM_ACTIONS):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 6, 5)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.conv3 = nn.Conv2d(16, 120, 5)
        self.pool = nn.AvgPool2d(2, 2)
        self.fc1 = nn.Linear(120, 84)
        self.fc2 = nn.Linear(84, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.relu(self.conv3(x)).reshape(x.size(0), 120)
        return self.fc2(self.relu(self.fc1(x)))


def augment(x):
    """x: (B, 10, 3, 32, 32) float [0,1]. 10장 모두에 같은 변화"""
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


def recall(conf):
    return {ACTION_NAMES[i]: (float(100 * conf[i, i] / conf[i].sum()) if conf[i].sum() else None)
            for i in range(NUM_ACTIONS)}


@torch.no_grad()
def evaluate(net, Xva, yva_np, yva_t):
    net.eval()
    outs, mouts = [], []
    for s in range(0, len(Xva), 512):
        x = Xva[s:s + 512].float().div(255)
        outs.append(net(x.reshape(len(x), -1, IMG, IMG)))
        mouts.append(net(x.flip(-1).reshape(len(x), -1, IMG, IMG)))
    lo, lm = torch.cat(outs), torch.cat(mouts)
    po, pm = lo.clone(), lm.clone()
    if DROP_STOP:
        po[:, STOP] = -torch.inf
        pm[:, STOP] = -torch.inf
    po, pm = po.argmax(1).cpu().numpy(), pm.argmax(1).cpu().numpy()
    ym = yva_np.copy()
    t = (ym == RIGHT) | (ym == LEFT)
    ym[t] = RIGHT + LEFT - ym[t]
    co = np.zeros((NUM_ACTIONS, NUM_ACTIONS), np.int64)
    cm = np.zeros_like(co)
    np.add.at(co, (yva_np, po), 1)
    np.add.at(cm, (ym, pm), 1)
    rc = recall(co + cm)
    return {"val_loss": float(F.cross_entropy(lo, yva_t).item()),
            "val_acc": float(100 * (po == yva_np).mean()),
            "val_bacc": float(np.mean([rc[n] for n in ACTION_NAMES[:3]])),
            "recall": rc, "original_recall": recall(co), "mirrored_recall": recall(cm),
            "confusion": (co + cm).tolist()}


def train_all(device):
    split = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    train_laps = [load_lap(p) for p in split["train_laps"]]
    val_laps = [load_lap(p) for p in split["val_laps"]]
    cfgs = {json.dumps(l["config"], sort_keys=True) for l in train_laps + val_laps}
    assert len(cfgs) == 1, "수집 설정이 서로 다른 바퀴가 섞여 있습니다"
    collect_config = train_laps[0]["config"]
    raw = sum(l["raw_n"] for l in train_laps + val_laps)
    kept = sum(l["kept_n"] for l in train_laps + val_laps)
    print(f"바퀴 train {len(train_laps)} / val {len(val_laps)} (split: {SPLIT_JSON}), "
          f"정지 프레임 삭제 {raw} -> {kept} 프레임")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"offsets": OFFSETS, "control_hz": collect_config["control_hz"], "collect_config": collect_config,
              "experiment": EXPERIMENT, "train_seeds": list(TRAIN_SEEDS), "split_source": str(SPLIT_JSON),
              "split": split, "flip_prob": FLIP_PROB, "augment": AUGMENT, "drop_stop": DROP_STOP,
              "timeline": "stop frames removed (pre-start standing frames kept); missing history = oldest frame",
              "validation_score": "mean recall of FWD RIGHT LEFT on original plus mirrored validation",
              "configs": {}, "runs": {}}
    for cname, offsets in OFFSETS.items():
        Xtr, ytr = zip(*[build_samples(l, offsets) for l in train_laps])
        Xva, yva = zip(*[build_samples(l, offsets) for l in val_laps])
        X_train, y_train = np.concatenate(Xtr), np.concatenate(ytr)
        X_val, y_val = np.concatenate(Xva), np.concatenate(yva)
        eff = np.bincount(y_train, minlength=NUM_ACTIONS).astype(np.float64)
        eff[[RIGHT, LEFT]] = (1 - FLIP_PROB) * eff[[RIGHT, LEFT]] + FLIP_PROB * eff[[LEFT, RIGHT]]
        class_w = np.zeros(NUM_ACTIONS)
        class_w[eff > 0] = np.minimum(eff.sum() / (NUM_ACTIONS * eff[eff > 0]), CLASS_W_MAX)
        report["configs"][cname] = {"offsets": offsets, "train_samples": int(len(y_train)),
                                    "val_samples": int(len(y_val)),
                                    "train_counts": np.bincount(y_train, minlength=4).tolist(),
                                    "val_counts": np.bincount(y_val, minlength=4).tolist(),
                                    "class_weights": class_w.tolist()}
        print(f"\n[{cname}] 프레임 {offsets} 스텝 전 | train {len(y_train)} / val {len(y_val)} | "
              f"가중치 {np.round(class_w, 2).tolist()}")
        Xtr_t, ytr_t = torch.from_numpy(X_train).to(device), torch.from_numpy(y_train).to(device)
        Xva_t, yva_t = torch.from_numpy(X_val).to(device), torch.from_numpy(y_val).to(device)
        wt = torch.tensor(class_w, dtype=torch.float32, device=device)
        for seed in TRAIN_SEEDS:
            torch.manual_seed(seed)
            np.random.seed(seed)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(seed)
            net = MyLeNet().to(device)
            opt = torch.optim.Adam(net.parameters(), lr=EXPERIMENT["lr"])
            loss_fn = nn.CrossEntropyLoss(weight=wt)
            key = f"{cname}_seed{seed}"
            best, hist, t0 = None, [], time.perf_counter()
            for ep in range(EXPERIMENT["epochs"]):
                net.train()
                perm = torch.randperm(len(ytr_t), device=device)
                tot, nb = 0.0, 0
                for s in range(0, len(perm), BATCH):
                    ii = perm[s:s + BATCH]
                    x = Xtr_t[ii].float().div(255)
                    lab = ytr_t[ii].clone()
                    flip = torch.rand(len(ii), device=device) < FLIP_PROB
                    x[flip] = x[flip].flip(-1)
                    turn = flip & ((lab == RIGHT) | (lab == LEFT))
                    lab[turn] = RIGHT + LEFT - lab[turn]
                    if AUGMENT:
                        x = augment(x)
                    opt.zero_grad()
                    loss = loss_fn(net(x.reshape(len(ii), -1, IMG, IMG)), lab)
                    loss.backward()
                    opt.step()
                    tot, nb = tot + loss.item(), nb + 1
                m = evaluate(net, Xva_t, y_val, yva_t)
                hist.append({"epoch": ep + 1, "train_loss": tot / nb, "val_acc": m["val_acc"], "val_bacc": m["val_bacc"]})
                if best is None or m["val_bacc"] > best["val_bacc"]:
                    ck = OUTPUT_DIR / f"{key}_best_val_bacc.pt"
                    best = {"epoch": ep + 1, **m, "checkpoint": str(ck)}
                    torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
                                "offsets": offsets, "config": cname, "seed": seed, "epoch": ep + 1, "metrics": m,
                                "img": IMG, "drop_stop": DROP_STOP, "action_names": ACTION_NAMES,
                                "control_hz": collect_config["control_hz"], "collect_config": collect_config,
                                "experiment": EXPERIMENT}, ck)
            report["runs"][key] = {"config": cname, "seed": seed, "best": best, "history": hist,
                                   "training_seconds": time.perf_counter() - t0}
            r = best["recall"]
            print(f"  {key}: best ep {best['epoch']:2d}  원본 acc {best['val_acc']:.2f}%  합산 bacc {best['val_bacc']:.2f}%"
                  f"  (전진 {r['FWD']:.1f} / 우 {r['RIGHT']:.1f} / 좌 {r['LEFT']:.1f})  {report['runs'][key]['training_seconds']:.0f}s",
                  flush=True)
            (OUTPUT_DIR / "results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def summarize(report):
    print("\n[요약] 시드 평균 ± 표준편차 (검증 바퀴 같음, 점수 = 원본+반전 전진·우·좌 재현율 평균)")
    for cname in OFFSETS:
        runs = [r for r in report["runs"].values() if r["config"] == cname]
        if not runs:
            continue
        acc = np.array([r["best"]["val_acc"] for r in runs])
        bacc = np.array([r["best"]["val_bacc"] for r in runs])
        rec = {n: np.mean([r["best"]["recall"][n] for r in runs]) for n in ACTION_NAMES[:3]}
        sd = lambda v: f"{v.std(ddof=1):.2f}" if len(v) > 1 else "-"
        print(f"  {cname:<8} 원본 acc {acc.mean():.2f}±{sd(acc)}  합산 bacc {bacc.mean():.2f}±{sd(bacc)}  "
              f"재현율 전진 {rec['FWD']:.1f} / 우 {rec['RIGHT']:.1f} / 좌 {rec['LEFT']:.1f}")


def export(report):
    import onnx
    import onnxruntime as ort
    cname = EXPORT_CONFIG
    key, run = max(((k, r) for k, r in report["runs"].items() if r["config"] == cname),
                   key=lambda kr: kr[1]["best"]["val_bacc"])
    best = run["best"]
    ck_path = PROJECT_ROOT / best["checkpoint"]
    ck = torch.load(ck_path, map_location="cpu", weights_only=True)
    offsets = list(ck["offsets"])
    net = MyLeNet().eval()
    net.load_state_dict(ck["state_dict"], strict=True)
    cc = ck["collect_config"]
    hz = cc["control_hz"]
    # 실제 검증 바퀴 화면으로 torch / onnxruntime 결과 비교용 입력
    lap = load_lap(report["split"]["val_laps"][0])
    X, _ = build_samples(lap, offsets)
    sel = np.linspace(0, len(X) - 1, 16).astype(int)
    check = np.ascontiguousarray(X[sel].astype(np.float32).reshape(len(sel), N_FRAMES * 3, IMG, IMG) / 255)

    name = f"w10_policy_{cname}_seed{run['seed']}_ep{ck['epoch']}_val_bacc"
    out_dir = PROJECT_ROOT / "model"
    onnx_path, json_path = out_dir / f"{name}.onnx", out_dir / f"{name}.json"
    with tempfile.TemporaryDirectory(prefix=".export-", dir=out_dir) as tmp:
        t_onnx = Path(tmp) / onnx_path.name
        torch.onnx.export(net, torch.from_numpy(check[:1]), str(t_onnx), input_names=["input"],
                          output_names=["logits"], opset_version=20, dynamo=False,
                          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
        model = onnx.load(t_onnx)
        onnx.checker.check_model(model)
        opset = max(i.version for i in model.opset_import if i.domain in ("", "ai.onnx"))
        if model.ir_version > 10 or opset > 20:
            raise RuntimeError(f"로봇 런타임(onnxruntime 1.18) 범위 초과: IR {model.ir_version}, opset {opset}")
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        sess = ort.InferenceSession(str(t_onnx), so, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        max_diff = 0.0
        for b in (check[:1], check, check[:, :, :, ::-1].copy()):
            o = sess.run(None, {inp.name: b})[0]
            with torch.no_grad():
                t = net(torch.from_numpy(b)).numpy()
            np.testing.assert_allclose(o, t, rtol=1e-4, atol=1e-4)
            np.testing.assert_array_equal(o[:, :3].argmax(1), t[:, :3].argmax(1))
            max_diff = max(max_diff, float(np.abs(o - t).max()))
        window = max(offsets) + 1
        cfg = {
            "onnx": onnx_path.name, "input_name": inp.name,
            "stack": window,
            "_stack_note": (f"예전 주행 스크립트가 연속 {N_FRAMES}장으로 잘못 쌓지 않도록 기록 창 길이({window})를 적음 → "
                            f"채널 수 검사에서 멈춤. frame_offsets 를 아는 drive/drive_policy_1207_2s.py 로 주행"),
            "frame_offsets": offsets,
            "frame_offsets_sec": [round(o / hz, 3) for o in offsets],
            "history_frames": window,
            "input_shape": [1, N_FRAMES * 3, IMG, IMG],
            "preprocess": ("camera BGR -> cv2.resize(32x32, INTER_AREA) -> RGB -> CHW uint8; keep the last "
                           f"{window} control-step frames; take frames {offsets} steps ago (oldest->newest) -> "
                           f"({N_FRAMES * 3},32,32) float32 / 255; before start, fill history with standing frames"),
            "control_hz": hz, "action_names": ck["action_names"], "collect_config": cc,
            "train_preprocess": {"DROP_STOP": ck["drop_stop"], "timeline": report["timeline"]},
            "best_epoch": ck["epoch"], "seed": ck["seed"], "experiment": ck["experiment"], "selection": "val_bacc",
            "val_acc": best["val_acc"], "val_balanced_acc": best["val_bacc"],
            "validation_score": report["validation_score"],
            "train_samples": report["configs"][cname]["train_samples"],
            "val_samples": report["configs"][cname]["val_samples"],
            "split_source": report["split_source"],
            "source_checkpoint": str(ck_path.relative_to(PROJECT_ROOT)),
            "source_checkpoint_sha256": hashlib.sha256(ck_path.read_bytes()).hexdigest(),
            "onnx_validation": {"ir_version": model.ir_version, "opset": opset, "max_abs_diff": max_diff,
                                "original_and_mirrored_test_samples": int(len(check) * 2), "argmax_matches": True},
        }
        (Path(tmp) / json_path.name).write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(t_onnx, onnx_path)
        os.replace(Path(tmp) / json_path.name, json_path)
    print(f"\n내보내기 {key} (ep {ck['epoch']}): 원본 acc {best['val_acc']:.2f}% / 합산 bacc {best['val_bacc']:.2f}%")
    print(f"  ONNX IR {model.ir_version}, opset {opset}, torch/onnx 최대 차이 {max_diff:.2e}")
    print(f"  저장 {onnx_path.relative_to(PROJECT_ROOT)} / {json_path.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="저장된 results.json 에서 내보내기만")
    args = ap.parse_args()
    if args.export:
        report = json.loads((OUTPUT_DIR / "results.json").read_text(encoding="utf-8"))
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(CPU_THREADS)
        print("Device:", device, "| torch", torch.__version__)
        report = train_all(device)
    summarize(report)
    export(report)


if __name__ == "__main__":
    main()
