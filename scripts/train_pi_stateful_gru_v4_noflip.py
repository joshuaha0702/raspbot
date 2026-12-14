#!/usr/bin/env python3
"""Train stateful GRUs from scratch without horizontal flipping.

Uses 48 intact old training laps and 35 new training laps; retains the
original 12 and new 8 validation laps. No v1/v2/v3 weights are loaded.
"""
import argparse

import torch
from torch.nn import functional as F

import train_pi_stateful_gru as training
import train_pi_stateful_gru_v2 as source


DEFAULT_OUT = training.data.ROOT / "analysis/pi_stateful_gru_speed100_v4_noflip"
OUT = DEFAULT_OUT


def noflip_augment(images, labels):
    """Keep the camera's left-facing orientation throughout a lap."""
    images = images.clone()
    gain = 1 + (torch.rand((), device=images.device) - .5) * .4
    bias = (torch.rand((), device=images.device) - .5) * .2
    images = (images - .5) * gain + .5 + bias
    size = images.shape[-1]
    radius = size // 16
    x, y = torch.randint(2 * radius + 1, (2,), device=images.device).tolist()
    images = F.pad(images, (radius,) * 4, mode="replicate")[:, :, y:y+size, x:x+size]
    return (images + torch.randn_like(images) * .02).clamp(0, 1), labels


def prepare():
    source.OUT = OUT
    cfg, laps, train_names, val_names, tr, va, audit = source.prepare("mixed")
    assert audit["old_train_laps"] == 48 and audit["new_train_laps"] == 35
    assert audit["old_val_laps"] == 12 and audit["new_val_laps"] == 8
    cfg["augmentation"] = {
        "horizontal_flip": False,
        "brightness_contrast": "whole-lap gain 0.8..1.2 and bias -0.1..0.1",
        "translation": "whole-lap integer shift up to 2 pixels",
        "noise": "independent Gaussian sigma 0.02 on images",
        "ultrasonic": "unchanged",
    }
    return cfg, laps, train_names, val_names, tr, va, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--mlp-head", action="store_true", help="Compare a 64→32→4 action head.")
    parser.add_argument("--spatial-grid", action="store_true", help="Compare the MLP model with a 3×3 last convolution.")
    args = parser.parse_args()
    run(args.audit_only, args.mlp_head, args.spatial_grid)


def run(audit_only, mlp_head, spatial_grid=False):
    global OUT
    OUT = DEFAULT_OUT
    tag = "pi_spd100_stateful_gru_v4_noflip"
    if spatial_grid:
        OUT = training.data.ROOT / "analysis/pi_stateful_gru_speed100_v6_grid3_noflip"
        tag = "pi_spd100_stateful_gru_v6_grid3_noflip"
    elif mlp_head:
        OUT = training.data.ROOT / "analysis/pi_stateful_gru_speed100_v5_mlp32_noflip"
        tag = "pi_spd100_stateful_gru_v5_mlp32_noflip"
    if audit_only:
        prepare()
        return
    training.OUT = OUT
    training.STATUS = OUT / "STATUS.md"
    training.RUN_TAG = tag
    training.MLP_HEAD_WIDTH = 32 if mlp_head or spatial_grid else None
    training.FINAL_CONV_KERNEL = 3 if spatial_grid else 5
    training.RUN_DATE = "20261211"
    training.VALIDATION_REFERENCE = None
    training.VERIFY_FULL_MANIFEST = False
    training.AUGMENT = noflip_augment
    training.AUGMENTATION_NOTE = "no horizontal flip; whole-lap gain/bias and translation; pixel noise"
    training.MIRROR_CLASS_WEIGHTS = False
    training.data.prepare = prepare
    training.main()


if __name__ == "__main__":
    main()
