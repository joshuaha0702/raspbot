#!/usr/bin/env python3
"""Fine-tune each v1 stateful GRU on the 35 new training laps only.

Run from the repository root:
    raspbot/bin/python scripts/train_pi_stateful_gru_v3.py --audit-only
    raspbot/bin/python scripts/train_pi_stateful_gru_v3.py
"""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import train_pi_stateful_gru as base
import train_pi_stateful_gru_v2 as source


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "analysis/pi_stateful_gru_speed100_20261210"
OUT = ROOT / "analysis/pi_stateful_gru_speed100_v3"
MAX_EPOCHS = 30
PATIENCE = 6
LR = 1e-4


def prepare():
    source.OUT = OUT
    cfg, laps, train_names, val_names, tr, va, audit = source.prepare("new_only")
    assert len(train_names) == 35 and len(val_names) == 20
    assert audit["old_train_laps"] == 0 and audit["new_train_laps"] == 35
    assert audit["old_val_targets"] == 2282
    return cfg, laps, train_names, val_names, tr, va, audit


def metrics_by_source(labels, logits, old_count):
    pred = logits[:, :3].argmax(1)
    return {"old": base.data.metrics(labels[:old_count], pred[:old_count]),
            "new": base.data.metrics(labels[old_count:], pred[old_count:]),
            "combined": base.data.metrics(labels, pred)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    cfg, laps, train_names, val_names, tr, va, audit = prepare()
    if args.audit_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for v3 training")
    torch.set_num_threads(3)
    base.OUT = OUT
    base.STATUS = OUT / "STATUS.md"
    base.RUN_TAG = "pi_spd100_stateful_gru_v3"
    base.RUN_DATE = "20261211"
    base.data.OUT = OUT
    env = base.data.policy_classes()
    train = base.prepare_laps(laps, train_names, tr, env)
    val = base.prepare_laps(laps, val_names, va, env)
    old_count = audit["old_val_targets"]
    count = np.bincount(tr[1], minlength=4).astype(float)
    count[1:3] = count[1:3].mean()
    weight = torch.tensor([*np.minimum(count.sum() / (3 * count[:3]), 5), 0],
                          device="cuda", dtype=torch.float32)
    settings = {"source": "v1 same-seed checkpoints", "train": "new 35 laps only",
                "validation": "old 12 and new 8 laps, separate metrics",
                "selection": "highest new-validation FWD/LEFT mean recall; epoch 0 eligible",
                "seeds": [0, 1, 2], "variants": ["rgb", "rgb_us"],
                "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "lr": LR,
                "optimizer": "fresh Adam", "tbptt_steps": 60, "gradient_clip": 5,
                "sequence_batch": 1, "loss_weights": weight.cpu().tolist()}
    base.data.write_json(OUT / "settings.json", settings)
    results = {}
    selected = V1 / "selected_models.json"
    v1_results = json.loads(selected.read_text())
    for seed in range(3):
        for uses_us in (False, True):
            kind = "rgb_us" if uses_us else "rgb"
            key = f"{kind}_seed{seed}"
            result_path = OUT / f"{key}_result.json"
            if result_path.exists():
                result = json.loads(result_path.read_text())
                assert (OUT / result["onnx"]).is_file()
                results[key] = result
                continue
            torch.manual_seed(seed)
            checkpoint = V1 / f"{key}_best.pt"
            assert checkpoint.is_file() and key in v1_results
            checkpoint_sha = base.data.sha(checkpoint)
            net = base.StatefulNet(uses_us).cuda()
            net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            optimizer = torch.optim.Adam(net.parameters(), lr=LR)
            rng = np.random.default_rng(seed)
            baseline_logits = base.evaluate(net, val)
            baseline_metrics = metrics_by_source(va[1], baseline_logits, old_count)
            best_score = baseline_metrics["new"]["fwd_left_mean_recall"]
            best_epoch = 0
            best_metrics = baseline_metrics
            best_logits = baseline_logits.copy()
            best_weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            history = [{"epoch": 0, "loss": None, "metrics": baseline_metrics}]
            stale = 0
            for epoch in range(1, MAX_EPOCHS + 1):
                net.train()
                loss_sum = 0.0
                steps = 0
                for idx in rng.permutation(len(train)):
                    lap = train[idx]
                    images = torch.from_numpy(lap["frames"]).cuda().float() / 255
                    labels = torch.from_numpy(lap["labels"]).cuda()
                    mask = torch.from_numpy(lap["mask"]).cuda()
                    distance = torch.from_numpy(lap["distance"]).cuda()
                    images, labels = base.augment(images, labels)
                    hidden = torch.zeros(1, 1, 64, device="cuda")
                    for start in range(0, len(images), 60):
                        end = start + 60
                        optimizer.zero_grad(set_to_none=True)
                        logits, hidden = net.sequence(images[start:end], hidden, distance[start:end])
                        selected_mask = mask[start:end]
                        if selected_mask.any():
                            loss = F.cross_entropy(logits[selected_mask],
                                                   labels[start:end][selected_mask], weight=weight)
                            if not torch.isfinite(loss):
                                raise RuntimeError(f"Nonfinite loss at {key} epoch {epoch}")
                            loss.backward()
                            nn.utils.clip_grad_norm_(net.parameters(), 5)
                            optimizer.step()
                            loss_sum += loss.item()
                            steps += 1
                        hidden = hidden.detach()
                candidate_logits = base.evaluate(net, val)
                candidate_metrics = metrics_by_source(va[1], candidate_logits, old_count)
                score = candidate_metrics["new"]["fwd_left_mean_recall"]
                history.append({"epoch": epoch, "loss": loss_sum / max(steps, 1),
                                "metrics": candidate_metrics})
                if score > best_score + 1e-9:
                    best_score = score
                    best_epoch = epoch
                    best_metrics = candidate_metrics
                    best_logits = candidate_logits.copy()
                    best_weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                    stale = 0
                    torch.save(best_weights, OUT / f"{key}_best.pt")
                else:
                    stale += 1
                base.data.write_json(OUT / f"{key}_history.json", history)
                print(f"{key} epoch {epoch}/{MAX_EPOCHS}: new {score:.2f}% "
                      f"best {best_score:.2f}% at {best_epoch}; old "
                      f"{candidate_metrics['old']['fwd_left_mean_recall']:.2f}%", flush=True)
                if stale >= PATIENCE:
                    break
            if best_epoch == 0:
                torch.save(best_weights, OUT / f"{key}_best.pt")
            net.load_state_dict(best_weights)
            cfg_for_export = copy.deepcopy(cfg)
            cfg_for_export["finetune"] = {"source_checkpoint": str(checkpoint.relative_to(ROOT)),
                                          "source_checkpoint_sha256": checkpoint_sha,
                                          "train_laps": 35, "old_train_laps": 0,
                                          "learning_rate": LR, "best_finetune_epoch": best_epoch,
                                          "baseline_metrics": baseline_metrics,
                                          "selected_metrics": best_metrics}
            stem, meta = base.export(net, kind, seed, best_epoch, best_score, val,
                                     best_logits, cfg_for_export)
            np.savez_compressed(OUT / f"{key}_predictions.npz", logits=best_logits,
                                labels=va[1])
            result = {"seed": seed, "variant": kind, "source_checkpoint": str(checkpoint.relative_to(ROOT)),
                      "source_sha256": checkpoint_sha, "epoch": best_epoch,
                      "baseline": baseline_metrics, "selected": best_metrics,
                      "onnx": stem + ".onnx", "json": stem + ".json",
                      "sha256": {"onnx": base.data.sha(OUT / (stem + ".onnx")),
                                 "json": base.data.sha(OUT / (stem + ".json"))},
                      "validation": meta["validation"]}
            base.data.write_json(result_path, result)
            results[key] = result
            base.data.write_json(OUT / "selected_models.json", results)
            print(f"Finished {key}: v1 new {baseline_metrics['new']['fwd_left_mean_recall']:.2f}% "
                  f"-> v3 {best_score:.2f}%, epoch {best_epoch}", flush=True)
    base.data.write_json(OUT / "selected_models.json", results)
    (OUT / "STATUS.md").write_text("# v3 fine-tuning complete\n\n" +
                                   "\n".join(f"- {k}: epoch {r['epoch']}, new "
                                             f"{r['selected']['new']['fwd_left_mean_recall']:.2f}%, old "
                                             f"{r['selected']['old']['fwd_left_mean_recall']:.2f}%"
                                             for k, r in results.items()) + "\n")


if __name__ == "__main__":
    main()
