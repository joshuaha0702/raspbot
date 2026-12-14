#!/usr/bin/env python3
"""Train the no-flip 64×64 stateful GRU with the 64→32→4 action head."""
import argparse
import json

import numpy as np

import train_pi_stateful_gru as training
from train_pi_stateful_gru_v4_noflip import noflip_augment


ROOT = training.data.ROOT
SNAPSHOT = ROOT / "pi_snapshot_20261211"
OUT = ROOT / "analysis/pi_stateful_gru_speed100_v7_64_noflip"
VALIDATION_IDS = {10, 11, 12, 22, 23, 24, 42, 43, 44, 45}
ACTION_MAP = [0, 1, 2, 3, 2, 1]


def scored_targets(laps, names):
    labels, targets = [], []
    for name in names:
        lap = laps[name]
        actions = lap["actions"]
        moving = np.flatnonzero(actions != 3)
        timeline = np.r_[np.arange(moving[0]), moving]
        frames = lap["frames"][timeline].astype(np.int16)
        duplicate = np.r_[False, np.abs(np.diff(frames, axis=0)).mean((1, 2, 3)) < .5]
        ids = timeline[(actions[timeline] != 3) & ~duplicate]
        labels.extend(actions[ids])
        targets.extend((name, int(i)) for i in ids)
    return None, np.array(labels, dtype=np.int64), targets


def prepare():
    OUT.mkdir(exist_ok=True)
    source = json.loads((SNAPSHOT / "laps_64_audit.json").read_text())
    cfg = json.loads((training.data.SNAP / "pi_models/spd100.json").read_text())
    laps, hashes, train, val = {}, {}, [], []
    for row in source["rows"]:
        path = SNAPSHOT / "laps_64" / row["name"]
        digest = training.data.sha(path)
        if digest != row["sha256"]:
            raise ValueError(f"{path.name} changed after audit")
        with np.load(path, allow_pickle=False) as z:
            raw = {key: z[key] for key in ("frames", "actions", "ultrasonic")}
            config = json.loads(str(z["config"]))
        if any(config.get(key) != value for key, value in source["config"].items()):
            raise ValueError(f"{path.name} configuration differs from the audit")
        raw["actions"] = np.asarray(ACTION_MAP, dtype=np.int64)[raw["actions"]]
        name = path.relative_to(ROOT).as_posix()
        laps[name] = raw
        hashes[name] = digest
        lap_id = int(path.name.split("_")[1])
        (val if lap_id in VALIDATION_IDS else train).append(name)

    assert len(train) == 39 and len(val) == 10
    tr, va = scored_targets(laps, train), scored_targets(laps, val)
    split = dict(train_laps=train, val_laps=val)
    audit = dict(split=split, sha256=hashes,
                 train_support=np.bincount(tr[1], minlength=4).tolist(),
                 val_support=np.bincount(va[1], minlength=4).tolist())
    audit_path = OUT / "data_audit.json"
    if audit_path.exists() and json.loads(audit_path.read_text()) != audit:
        raise RuntimeError("Audited training inputs changed")
    training.data.write_json(audit_path, audit)
    training.data.write_json(OUT / "split.json", split)
    cfg["split"] = split
    cfg["collect_config"].update(source["config"])
    cfg["raw_action_mapping"] = dict(enumerate(ACTION_MAP))
    cfg["augmentation"] = dict(horizontal_flip=False, translation_max_pixels=4,
                               contrast_gain=[.8, 1.2], brightness_bias=[-.1, .1],
                               gaussian_noise_sigma=.02)
    print(f"64×64 audit: {len(train)} training laps / {len(tr[1])} targets, "
          f"{len(val)} validation laps / {len(va[1])} targets", flush=True)
    return cfg, laps, train, val, tr, va, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    if parser.parse_args().audit_only:
        prepare()
        return

    training.OUT = OUT
    training.STATUS = OUT / "STATUS.md"
    training.RUN_TAG = "pi_spd100_stateful_gru_v7_64_noflip"
    training.RUN_DATE = "20261211"
    training.IMAGE_SIZE = 64
    training.FINAL_CONV_KERNEL = 3
    training.MLP_HEAD_WIDTH = 32
    training.VALIDATION_REFERENCE = None
    training.VERIFY_FULL_MANIFEST = False
    training.AUGMENT = noflip_augment
    training.AUGMENTATION_NOTE = "no horizontal flip; gain/bias, translation up to 4 pixels, pixel noise"
    training.MIRROR_CLASS_WEIGHTS = False
    training.data.prepare = prepare
    training.main()


if __name__ == "__main__":
    main()
