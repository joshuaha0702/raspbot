#!/usr/bin/env python3
"""Train speed100 stateful GRU v2 on old human laps plus new wall-following laps.

Run from the repository root:
    raspbot/bin/python scripts/train_pi_stateful_gru_v2.py --audit-only
    raspbot/bin/python scripts/train_pi_stateful_gru_v2.py

The 12 original validation laps stay held out. Eight of the 43 new laps are
held out separately; the remaining 35 join the 48 intact original training laps.
Raw action 4 has the same recorded wheels as LEFT (2), and 5 as RIGHT (1).
"""
import argparse
import copy
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

import train_pi_stateful_gru as training


ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "pi_snapshot_20261210"
LAP_DIR = SNAP / "human_laps"
OUT = ROOT / "analysis/pi_stateful_gru_speed100_v2"
NEW_START, NEW_END = 120, 162
ACTION_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 2, 5: 1}
CONFIG_KEYS = ("control_hz", "img_w", "img_h", "camera_pan", "camera_tilt",
               "speed_forward", "turn_outer", "turn_inner")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(train_mode="mixed"):
    if train_mode not in ("mixed", "new_only"):
        raise ValueError(train_mode)
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((SNAP / "pi_models/spd100.json").read_text())
    manifest = json.loads((SNAP / "manifest.json").read_text())
    entries = {Path(e["path"]).name: e for e in manifest
               if e["path"].startswith("human_laps/") and e.get("valid")}
    old_train_all = [Path(p).name for p in cfg["split"]["train_laps"]]
    old_val = [Path(p).name for p in cfg["split"]["val_laps"]]
    assert len(old_train_all) == 50 and len(old_val) == 12
    assert not set(old_train_all) & set(old_val)
    new_names = [f"lap_{i:03d}_tilt20_spd100_hz30.npz"
                 for i in range(NEW_START, NEW_END + 1)]
    assert len(new_names) == 43 and not set(new_names) & set(old_val)
    replaced = {f"lap_{i:03d}_tilt20_spd100_hz30.npz" for i in (120, 121)}
    assert set(new_names) & set(old_train_all) == replaced, "Expected old 120/121 replacement"
    old_train = [name for name in old_train_all if name not in new_names]
    assert len(old_train) == 48
    rng = np.random.default_rng(20261211)
    # Keep at least one recorded right correction in validation.
    right_val = "lap_122_tilt20_spd100_hz30.npz"
    new_val = sorted([right_val] + rng.choice([n for n in new_names if n != right_val],
                                              size=7, replace=False).tolist())
    new_train = sorted(set(new_names) - set(new_val))
    train_names = (old_train + new_train) if train_mode == "mixed" else new_train
    val_names = old_val + new_val
    split = {"seed": 20261211,
             "old_train_laps": [f"pi_snapshot_20261210/human_laps/{n}" for n in old_train] if train_mode == "mixed" else [],
             "old_val_laps": [f"pi_snapshot_20261210/human_laps/{n}" for n in old_val],
             "new_train_laps": [f"pi_snapshot_20261210/human_laps/{n}" for n in new_train],
             "new_val_laps": [f"pi_snapshot_20261210/human_laps/{n}" for n in new_val],
             "train_laps": [f"pi_snapshot_20261210/human_laps/{n}" for n in train_names],
             "val_laps": [f"pi_snapshot_20261210/human_laps/{n}" for n in val_names]}
    laps = {}
    hashes = {}
    raw_counts = Counter()
    for name in train_names + val_names:
        path = LAP_DIR / name
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha(path)
        if name in entries and name not in new_names:
            assert digest == entries[name]["sha256"], name
        with np.load(path, allow_pickle=False) as z:
            assert set(z.files) >= {"frames", "actions", "timestamps", "ultrasonic", "config"}, name
            lap = {k: z[k].copy() for k in z.files}
        cc = json.loads(str(lap["config"]))
        assert all(cc[k] == cfg["collect_config"][k] for k in CONFIG_KEYS), name
        if name in new_names:
            assert cc["arc_outer"] == cc["turn_outer"] and cc["arc_inner"] == cc["turn_inner"], name
        frames, actions = lap["frames"], lap["actions"]
        assert frames.dtype == np.uint8 and frames.shape[1:] == (3, 32, 32), name
        assert len(frames) == len(actions) == len(lap["timestamps"]) == len(lap["ultrasonic"]), name
        assert len(actions) and np.all(np.diff(lap["timestamps"]) > 0), name
        assert set(map(int, np.unique(actions))) <= set(ACTION_MAP), name
        if name in new_names:
            raw_counts.update(map(int, actions))
        lap["actions"] = np.array([ACTION_MAP[int(a)] for a in actions], np.int64)
        laps[name] = lap
        hashes[name] = digest
    assert len(set(hashes.values())) == len(hashes), "Duplicate lap contents"

    def scored(names):
        images, labels, indices = [], [], []
        for name in names:
            lap = laps[name]
            actions = lap["actions"]
            moving = np.flatnonzero(actions != 3)
            assert len(moving), name
            keep = actions != 3
            keep[:moving[0]] = True
            timeline = np.flatnonzero(keep)
            frames = lap["frames"][timeline]
            duplicate = np.r_[False, np.abs(frames[1:].astype(np.int16) -
                                               frames[:-1].astype(np.int16)).mean((1, 2, 3)) < .5]
            target = timeline[(actions[timeline] != 3) & ~duplicate]
            images.append(lap["frames"][target])
            labels.append(actions[target])
            indices.extend((name, int(i)) for i in target)
        return np.concatenate(images), np.concatenate(labels), indices

    tr = scored(train_names)
    va = scored(val_names)
    old_va = scored(old_val)
    new_va = scored(new_val)
    assert len(old_va[1]) == 2282, "Original validation targets changed"
    audit = {"source": str(LAP_DIR.relative_to(ROOT)), "old_train_laps": 48 if train_mode == "mixed" else 0,
             "old_val_laps": 12, "new_train_laps": 35, "new_val_laps": 8,
             "replaced_old_train_names": sorted(set(old_train_all) & set(new_names)),
             "new_raw_action_counts": dict(sorted(raw_counts.items())),
             "raw_action_mapping": ACTION_MAP,
             "train_targets": len(tr[1]), "val_targets": len(va[1]),
             "old_val_targets": len(old_va[1]), "new_val_targets": len(new_va[1]),
             "train_support": np.bincount(tr[1], minlength=4).tolist(),
             "val_support": np.bincount(va[1], minlength=4).tolist(),
             "old_val_support": np.bincount(old_va[1], minlength=4).tolist(),
             "new_val_support": np.bincount(new_va[1], minlength=4).tolist(),
             "sha256": hashes, "split": split,
             "note": "Only held-out human action agreement is measured; wall distance and driving success require robot testing."}
    audit_path = OUT / "data_audit.json"
    if audit_path.exists():
        previous = json.loads(audit_path.read_text())
        if previous["sha256"] != hashes or previous["split"] != split:
            raise RuntimeError("v2 data or split changed; use a new output directory to train a new run")
    training.data.write_json(audit_path, audit)
    training.data.write_json(OUT / "split.json", split)
    cfg = copy.deepcopy(cfg)
    cfg["split"] = split
    cfg["raw_action_mapping"] = ACTION_MAP
    print(f"v2 audit: {len(train_names)} train laps / {len(tr[1])} targets; "
          f"{len(val_names)} val laps / {len(va[1])} targets "
          f"(old {len(old_va[1])}, new {len(new_va[1])})", flush=True)
    return cfg, laps, train_names, val_names, tr, va, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if args.audit_only:
        prepare()
        return
    training.OUT = OUT
    training.STATUS = OUT / "STATUS.md"
    training.RUN_TAG = "pi_spd100_stateful_gru_v2"
    training.RUN_DATE = "20261211"
    training.VALIDATION_REFERENCE = None
    training.VERIFY_FULL_MANIFEST = False  # Old 120/121 were replaced; prepare verifies every selected source.
    training.data.prepare = prepare
    training.main()


if __name__ == "__main__":
    main()
