#!/usr/bin/env python3
"""Fine-tune the v7 camera and ultrasound policies on recovery recordings."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import train_pi_stateful_gru as base
import train_pi_stateful_gru_64 as v7
from train_pi_stateful_gru_v4_noflip import noflip_augment


ROOT = base.data.ROOT
OUT = ROOT / "analysis/pi_stateful_gru_speed100_v8_64_recovery"
LR = 3e-5
EPOCHS = 8


def prepare(input_dir):
    cfg, laps, old_train, old_val, old_tr, old_va, old_audit = v7.prepare()
    expected = json.loads((v7.SNAPSHOT / "laps_64_audit.json").read_text())["config"]
    known = set(old_audit["sha256"].values())
    added = []
    digests = {}
    for path in sorted(input_dir.glob("lap_*.npz")):
        digest = base.data.sha(path)
        if digest in known:
            continue
        with np.load(path, allow_pickle=False) as z:
            config = json.loads(str(z["config"]))
            frames, actions, times, us = (z[k] for k in ("frames", "actions", "timestamps", "ultrasonic"))
        if any(config.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Collection settings differ from v7: {path.name}")
        n = len(frames)
        if (n < 2 or frames.shape != (n, 3, 64, 64) or frames.dtype != np.uint8
                or any(v.shape != (n,) for v in (actions, times, us))
                or actions.dtype.kind not in "iu" or not np.isin(actions, np.arange(6)).all()
                or not np.isfinite(times).all() or not (np.diff(times) > 0).all()
                or not np.isfinite(us).all()):
            raise ValueError(f"Invalid recovery recording: {path.name}")
        labels = np.asarray(v7.ACTION_MAP)[actions]
        if not np.any(labels != 3):
            raise ValueError(f"No movement in recovery recording: {path.name}")
        resolved = path.resolve()
        name = resolved.relative_to(ROOT).as_posix() if resolved.is_relative_to(ROOT) else str(resolved)
        laps[name] = dict(frames=frames, actions=labels, ultrasonic=us)
        added.append(name)
        digests[name] = digest
        known.add(digest)
    if len(added) < 2:
        raise ValueError("Need two distinct new recordings to keep recovery validation separate")

    # Choose a fixed lap-level split with both main actions in each group.
    rng = np.random.default_rng(7)
    n_val = max(1, round(len(added) * .25))
    for _ in range(200):
        new_val = sorted(rng.choice(added, size=n_val, replace=False).tolist())
        new_train = sorted(set(added) - set(new_val))
        new_tr = v7.scored_targets(laps, new_train)
        new_va = v7.scored_targets(laps, new_val)
        lengths = {name: len(laps[name]["actions"]) < 120 for name in added}
        mixed_lengths = len(set(lengths.values())) == 2 and n_val > 1
        representative = not mixed_lengths or (
            len({lengths[name] for name in new_train}) == 2
            and len({lengths[name] for name in new_val}) == 2
        )
        right_in_train = 1 in new_tr[1] or not any(1 in laps[name]["actions"] for name in added)
        if representative and right_in_train and {0, 2} <= set(new_tr[1]) and {0, 2} <= set(new_va[1]):
            break
    else:
        raise ValueError("Recovery train and validation each need forward and left labels")
    cfg["split"] = dict(train_laps=old_train + new_train, val_laps=old_val + new_val,
                        recovery_train_laps=new_train, recovery_val_laps=new_val)
    audit = dict(split=cfg["split"], sha256=digests, recovery_train_targets=len(new_tr[1]),
                 recovery_val_targets=len(new_va[1]))
    OUT.mkdir(exist_ok=True)
    path = OUT / "data_audit.json"
    has_training = any(OUT.glob("*_history.json"))
    if has_training and path.exists() and json.loads(path.read_text()) != audit:
        raise RuntimeError("Recovery dataset changed after this experiment was created")
    base.data.write_json(path, audit)
    env = base.data.policy_classes()
    return (cfg, base.prepare_laps(laps, old_train, old_tr, env),
            base.prepare_laps(laps, new_train, new_tr, env),
            base.prepare_laps(laps, old_val, old_va, env),
            base.prepare_laps(laps, new_val, new_va, env), old_va[1], new_tr[1], new_va[1])


def optimize_lap(net, optimizer, lap, weights):
    images = torch.from_numpy(lap["frames"]).cuda().float() / 255
    labels = torch.from_numpy(lap["labels"]).cuda()
    keep = torch.from_numpy(lap["mask"]).cuda()
    distance = torch.from_numpy(lap["distance"]).cuda()
    images, labels = noflip_augment(images, labels)
    hidden = images.new_zeros(1, 1, 64)
    for start in range(0, len(images), 60):
        chunk = slice(start, start + 60)
        optimizer.zero_grad(set_to_none=True)
        logits, hidden = net.sequence(images[chunk], hidden, distance[chunk])
        mask = keep[chunk]
        if mask.any():
            loss = F.cross_entropy(logits[mask], labels[chunk][mask], weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            optimizer.step()
        hidden = hidden.detach()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    cfg, old_train, new_train, old_val, new_val, old_y, train_y, new_y = prepare(args.input_dir)
    print(f"Audited {len(new_train)} recovery training and {len(new_val)} recovery validation recordings", flush=True)
    if args.audit_only:
        return
    torch.set_num_threads(3)
    base.OUT = OUT
    base.IMAGE_SIZE = 64
    base.FINAL_CONV_KERNEL = 3
    base.MLP_HEAD_WIDTH = 32
    base.RUN_TAG = "pi_spd100_stateful_gru_v8_64_recovery"
    base.RUN_DATE = "20261211"
    selected = json.loads((v7.OUT / "selected_models.json").read_text())
    original_audit = json.loads((v7.OUT / "data_audit.json").read_text())
    results = {}
    for variant in ("rgb", "rgb_us"):
        key = max((k for k in selected if selected[k]["variant"] == variant),
                  key=lambda k: selected[k]["score"])
        seed = selected[key]["seed"]
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        checkpoint = v7.OUT / f"{key}_best.pt"
        net = base.StatefulNet(variant == "rgb_us").cuda()
        net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        optimizer = torch.optim.Adam(net.parameters(), lr=LR)
        counts = np.bincount(train_y, minlength=4)[:3] + np.array(original_audit["train_support"][:3])
        weights = torch.tensor([*np.minimum(counts.sum() / (3 * counts), 5), 0],
                               device="cuda", dtype=torch.float32)
        history = []
        best_score = -1
        for epoch in range(EPOCHS + 1):
            if epoch:
                net.train()
                rehearsal = rng.choice(len(old_train), size=len(new_train),
                                       replace=len(old_train) < len(new_train))
                batch = new_train + [old_train[i] for i in rehearsal]
                for i in rng.permutation(len(batch)):
                    optimize_lap(net, optimizer, batch[i], weights)
            old_logits = base.evaluate(net, old_val)
            new_logits = base.evaluate(net, new_val)
            old_metrics = base.data.metrics(old_y, old_logits[:, :3].argmax(1))
            new_metrics = base.data.metrics(new_y, new_logits[:, :3].argmax(1))
            history.append(dict(epoch=epoch, old=old_metrics, recovery=new_metrics))
            old_floor = history[0]["old"]["fwd_left_mean_recall"] - 2
            score = new_metrics["fwd_left_mean_recall"]
            if old_metrics["fwd_left_mean_recall"] >= old_floor and score > best_score:
                best = history[-1]
                best_score = score
                best_state = copy.deepcopy(net.state_dict())
                best_logits = np.concatenate((old_logits, new_logits))
            base.data.write_json(OUT / f"{variant}_history.json", history)
        result = dict(best=best, baseline=history[0], parent=str(checkpoint.relative_to(ROOT)))
        if best["epoch"] > 0:
            net.load_state_dict(best_state)
            cfg["finetune"] = dict(result, lr=LR, max_epochs=EPOCHS, rehearsal="one original training recording per new recording")
            stem, _ = base.export(net, variant, seed, best["epoch"], best_score,
                                  old_val + new_val, best_logits, cfg)
            torch.save(net.cpu().state_dict(), OUT / f"{stem}.pt")
            result.update(onnx=f"{stem}.onnx", json=f"{stem}.json")
        results[variant] = result
        base.data.write_json(OUT / "results.json", results)


if __name__ == "__main__":
    main()
