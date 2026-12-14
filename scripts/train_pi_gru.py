#!/usr/bin/env python3
"""Train and export the paired speed100 GRU policies. Offline only."""
import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

import train_pi_current_rgb as previous

ROOT, SNAP = previous.ROOT, previous.SNAP
OUT = ROOT / "analysis/pi_gru21_speed100_20261210"
STATUS = SNAP / "GRU_EXPERIMENT_STATUS.md"
OFFSETS = np.arange(60, -1, -3)
EXPERIMENT = "gru21"

def configure_short_history():
    global OUT, STATUS, OFFSETS, EXPERIMENT
    OUT = ROOT / "analysis/pi_gru10_speed100_20261210"
    STATUS = SNAP / "GRU10_EXPERIMENT_STATUS.md"
    OFFSETS = np.arange(9, -1, -1)
    EXPERIMENT = "gru10"
NAMES = previous.NAMES


def update(message):
    temporary = STATUS.with_suffix(".tmp")
    temporary.write_text("# Speed100 CNN+GRU experiment\n\n" + message + "\n")
    temporary.replace(STATUS)
    print(message, flush=True)


class PolicyNet(nn.Module):
    def __init__(self, uses_us):
        super().__init__()
        self.uses_us = uses_us
        self.frame_count = len(OFFSETS)
        cnn = previous.CurrentCNN()
        self.encoder = nn.Sequential(
            cnn.conv1, nn.ReLU(), nn.AvgPool2d(2),
            cnn.conv2, nn.ReLU(), nn.AvgPool2d(2),
            cnn.conv3, nn.ReLU(), nn.Flatten(), cnn.fc1, nn.ReLU(),
        )
        self.gru = nn.GRU(84 + int(uses_us), 64, batch_first=True)
        self.classifier = nn.Linear(64, 4)

    def forward(self, image, ultrasonic=None):
        batch = image.shape[0]
        frames = image.reshape(batch * self.frame_count, 3, 32, 32)
        features = self.encoder(frames.contiguous(memory_format=torch.channels_last)).reshape(batch, self.frame_count, 84)
        if self.uses_us:
            features = torch.cat((features, ultrasonic.unsqueeze(-1)), dim=-1)
        hidden = features.new_zeros((1, batch, 64))
        sequence, _ = self.gru(features, hidden)
        return self.classifier(sequence[:, -1])


def windows(laps, names, data, env):
    frame_bank, sensor_bank, image_indices, steps = [], [], [], []
    expected = iter(data[2])
    for name in names:
        lap = laps[name]
        moving = np.flatnonzero(lap["actions"] != 3)
        frames, raw = lap["frames"][moving], lap["ultrasonic"][moving]
        base = sum(len(block) for block in frame_bank)
        frame_bank.append(frames)
        filt = env["UltrasonicFilter"](3, 1000)
        filtered = np.array([filt.step(int(value)) for value in raw], dtype=np.float32)
        sensor_bank.append(filtered)
        targets = {raw_index for lap_name, raw_index in data[2] if lap_name == name}
        builder = env["InputBuilder"](OFFSETS.tolist(), OFFSETS.tolist(), env["UltrasonicFilter"](3, 1000))
        for step, raw_index in enumerate(moving):
            if step == 0:
                builder.seed(frames[step], int(raw[step]))
            else:
                builder.push(frames[step], int(raw[step]))
            indices = np.maximum(step - OFFSETS, 0)
            image, distance = builder.inputs()
            np.testing.assert_array_equal(image, frames[indices].reshape(1, 3 * len(OFFSETS), 32, 32).astype(np.float32) / 255)
            np.testing.assert_array_equal(distance[0], filtered[indices])
            assert np.all(np.diff(indices) >= 0) and indices[-1] == step
            if raw_index in targets:
                assert next(expected) == (name, raw_index)
                steps.append(step)
                image_indices.append(indices + base)
    assert next(expected, None) is None
    ix = np.stack(image_indices)
    return np.concatenate(frame_bank), ix, np.concatenate(sensor_bank)[ix], np.array(steps)


def augment(image, labels):
    count = len(image)
    device = image.device
    flip = torch.rand(count, device=device) < .5
    image = torch.where(flip[:, None, None, None], image.flip(-1), image)
    labels = torch.where(flip & ((labels == 1) | (labels == 2)), 3 - labels, labels)
    shape = (count, 1, 1, 1)
    gain = 1 + (torch.rand(shape, device=device) - .5) * .4
    bias = (torch.rand(shape, device=device) - .5) * .2
    image = F.pad((image - .5) * gain + .5 + bias, (2, 2, 2, 2), mode="replicate")
    shifts = torch.randint(5, (count, 2), device=device)
    axis = torch.arange(32, device=device)
    image = image.permute(0, 2, 3, 1)[
        torch.arange(count, device=device)[:, None, None],
        shifts[:, 0, None, None] + axis[None, :, None],
        shifts[:, 1, None, None] + axis[None, None, :],
    ].permute(0, 3, 1, 2).contiguous()
    return (image + torch.randn_like(image) * .02).clamp(0, 1), labels


def gpu_data(windows_data, labels):
    bank, indices, sensors, _ = windows_data
    return tuple(torch.from_numpy(array).cuda() for array in (bank, indices, sensors, labels))


def batch(data, ids):
    bank, indices, sensors, labels = data
    return bank[indices[ids]].reshape(-1, 3 * len(OFFSETS), 32, 32).float() / 255, sensors[ids], labels[ids]


@torch.no_grad()
def predict(net, data, sensor_override=None):
    net.eval()
    logits = []
    for ids in torch.arange(len(data[1]), device="cuda").split(64):
        image, distance, _ = batch(data, ids)
        if sensor_override is not None:
            distance = sensor_override[ids]
        logits.append(net(image, distance if net.uses_us else None).cpu().numpy())
    return np.concatenate(logits)


def session(path, threads=1):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def export(net, tag, epoch, cfg, score, val_windows, gpu_logits, env):
    path = OUT / f"pi_spd100_{EXPERIMENT}_{tag}_ep{epoch}_20261210.onnx"
    model = copy.deepcopy(net).cpu().eval()
    count, window = len(OFFSETS), int(OFFSETS[0]) + 1
    shape = [1, 3 * count, 32, 32]
    inputs = (torch.zeros(shape),)
    names = ["image"]
    if net.uses_us:
        inputs += (torch.zeros(1, count),)
        names.append("ultrasonic")
    torch.onnx.export(model, inputs, str(path), input_names=names, output_names=["logits"],
                      opset_version=20, dynamo=False)
    graph = onnx.load(str(path))
    assert graph.ir_version <= 10
    onnx.checker.check_model(graph)
    metadata = dict(
        onnx=path.name, inputs={"image": shape}, input_shape=shape, stack=count, history_frames=window,
        control_hz=30, frame_offsets=OFFSETS.tolist(), frame_offsets_sec=(OFFSETS / 30).tolist(),
        action_names=NAMES, collect_config=cfg["collect_config"], split=cfg["split"],
        train_preprocess={"DROP_STOP": True, "DUP_THRESHOLD": .5},
        preprocess="640x480 BGR -> INTER_AREA 32x32 -> RGB CHW uint8 -> pack oldest to latest -> float32 / 255",
        startup="Reset at START, repeat first control-step image and first filtered distance. Ignore Enter-wait observations.",
        timeline="Offsets in control steps, on human replay STOP-compressed moving observations. Duplicate targets suppressed only for scoring/training.",
        architecture="Shared LeNet 84 features per frame, single forward GRU hidden64 with zero state every call, final output to four logits",
        fusion="Append one filtered scalar to the 84 image features at each timestep" if net.uses_us else "RGB only",
        parameter_count=sum(p.numel() for p in net.parameters()), best_epoch=epoch,
        seed=int(tag[-1]), val_balanced_acc=score, selection="FWD/LEFT mean recall, earliest epoch on ties")
    if hasattr(net, "export_metadata"):
        metadata.update(net.export_metadata())
        if not metadata.get("recurrent", False):
            assert not any(node.op_type in {"GRU", "LSTM", "RNN", "Scan", "Loop"} for node in graph.graph.node)
    if net.uses_us:
        metadata["inputs"]["ultrasonic"] = [1, count]
        metadata["ultrasonic_offsets"] = OFFSETS.tolist()
        metadata["ultrasonic_preprocess"] = cfg["ultrasonic_preprocess"].copy()
        metadata["ultrasonic_preprocess"]["history"] = f"{count} matched offsets, repeat first filtered START observation"
    previous.write_json(path.with_suffix(".json"), metadata)
    # Instantiate the Pi Policy using its actual class, with a bounded server ORT thread pool.
    env["ort"] = type("Runtime", (), {"InferenceSession": staticmethod(lambda p, **kwargs: session(p))})
    policy = env["Policy"](str(path))
    assert policy.window == window and policy.allowed == [0, 1, 2] and policy.uses_us == net.uses_us
    bank, index, distance, _ = val_windows
    logits, latency = [], []
    for ids, sensor in zip(index, distance):
        feed = {"image": bank[ids].reshape(shape).astype(np.float32) / 255}
        if net.uses_us:
            feed["ultrasonic"] = sensor[None]
        start = time.perf_counter()
        logits.append(policy.sess.run(None, feed)[0][0])
        latency.append((time.perf_counter() - start) * 1000)
    logits = np.stack(logits)
    np.testing.assert_allclose(logits, gpu_logits, atol=3e-4, rtol=2e-5)
    np.testing.assert_array_equal(logits[:, :3].argmax(1), gpu_logits[:, :3].argmax(1))
    # Check actual Policy action handling and tensor layout after startup and advancement.
    builder = policy.make_builder(False)
    builder.seed(bank[0], -1)
    image, sensor = builder.inputs()
    np.testing.assert_array_equal(image.reshape(count, 3, 32, 32)[0], bank[0].astype(np.float32) / 255)
    if net.uses_us:
        np.testing.assert_array_equal(sensor, np.ones((1, count), np.float32))
    builder.push(bank[1], 200)
    image, sensor = builder.inputs()
    np.testing.assert_array_equal(image.reshape(count, 3, 32, 32)[-1], bank[1].astype(np.float32) / 255)
    if net.uses_us:
        np.testing.assert_allclose(sensor[0, -1], .6)
    action, _ = policy.infer(image, sensor)
    assert action in [0, 1, 2]
    metadata["onnx_validation"] = dict(n=len(logits), max_logit_error=float(np.abs(logits-gpu_logits).max()),
                                        actions_exact=True, ir=graph.ir_version, opset=20,
                                        server_ort=ort.__version__, cpu_threads=1,
                                        cpu_batch1_median_ms=float(np.median(latency[20:])),
                                        cpu_batch1_p95_ms=float(np.quantile(latency[20:], .95)))
    previous.write_json(path.with_suffix(".json"), metadata)
    return path.name, metadata


def main(*, model_factory=PolicyNet, total_runs=6, completed_before=0, expected_audit=None, reference_targets=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    args = parser.parse_args()
    torch.set_num_threads(3)
    assert torch.cuda.is_available(), "CUDA unavailable"
    previous.OUT = OUT
    cfg, laps, train, val, tr, va, audit = previous.prepare()
    assert (len(tr[1]), len(va[1])) == (9350, 2282)
    if expected_audit is not None:
        assert audit == expected_audit
    env = previous.policy_classes()
    tw = windows(laps, train, tr, env)
    vw = windows(laps, val, va, env)
    train_gpu, val_gpu = gpu_data(tw, tr[1]), gpu_data(vw, va[1])
    np.save(OUT/"train_sensor_median.npy", np.median(tw[2][:,-1]))
    if reference_targets is None and EXPERIMENT == "gru10":
        reference_targets = ROOT/"analysis/pi_gru21_speed100_20261210/gru_validation_inputs.npz"
    if reference_targets is not None:
        with np.load(reference_targets) as old:
            for key, values in (("labels", va[1]), ("lap", [item[0] for item in va[2]]),
                                ("raw_index", [item[1] for item in va[2]]), ("step", vw[3])):
                np.testing.assert_array_equal(old[key], values)
    # Previous prepare writes a validation index under the new experiment directory.
    np.savez_compressed(OUT/"gru_validation_inputs.npz", bank=vw[0], indices=vw[1],
                        ultrasonic=vw[2], step=vw[3], labels=va[1],
                        lap=[item[0] for item in va[2]], raw_index=[item[1] for item in va[2]])
    counts = np.bincount(tr[1], minlength=4).astype(float)
    counts[1:3] = counts[1:3].mean()
    weights = torch.tensor([*np.minimum(counts.sum() / (3 * counts[:3]), 5), 0],
                           dtype=torch.float32, device="cuda")
    settings = dict(seeds=[0,1,2], epochs=args.epochs, batch=64, lr=.0003,
                    optimizer="Adam", weight=weights.tolist(), gradient_clip=5, device=torch.cuda.get_device_name(0),
                    startup_train=int((tw[3]<OFFSETS[0]).sum()), startup_val=int((vw[3]<OFFSETS[0]).sum()),
                    full_history_train=int((tw[3]>=OFFSETS[0]).sum()), full_history_val=int((vw[3]>=OFFSETS[0]).sum()))
    previous.write_json(OUT/"settings.json", settings)
    completed = {}
    progress = f"{EXPERIMENT.upper()} · {len(OFFSETS)} observations"
    for seed in settings["seeds"]:
        for uses_us in (False, True):
            tag = f"{'rgb_us' if uses_us else 'rgb'}_seed{seed}"
            result_path = OUT/f"{tag}_result.json"
            if result_path.exists():
                prior = json.loads(result_path.read_text())
                assert prior["epoch_budget"] == args.epochs
                completed[tag] = prior
                continue
            torch.manual_seed(seed)
            net = model_factory(uses_us).cuda().to(memory_format=torch.channels_last)
            optimizer = torch.optim.Adam(net.parameters(), lr=settings["lr"])
            rng = torch.Generator(device="cuda").manual_seed(seed)
            augmentation_rng = torch.cuda.get_rng_state()
            best = -1
            history_path = OUT/f"{tag}_history.json"
            history = json.loads(history_path.read_text()) if history_path.exists() else []
            if len(history) == args.epochs:
                selected = max(history, key=lambda row: row["val_bacc"])
                best, best_epoch = selected["val_bacc"], selected["epoch"]
                best_weights = torch.load(OUT/f"{tag}_best.pt", map_location="cpu")
                net.load_state_dict(best_weights)
                best_logits = predict(net, val_gpu)
            elif history:
                raise RuntimeError(f"{tag} has a partial run. Archive its history before restarting this seed.")
            start = time.perf_counter()
            update(f"{progress} · Training {tag} on {settings['device']} · 0/{args.epochs} epochs. Completed {list(completed)}.\n\n"
                   "Common targets: 9,350 train and 2,282 validation. Repeat-first Windows verified against Pi InputBuilder.")
            for epoch in range(len(history) + 1, args.epochs + 1):
                net.train()
                torch.cuda.set_rng_state(augmentation_rng)
                loss_sum = 0.
                for ids in torch.randperm(len(tr[1]), device="cuda", generator=rng).split(settings["batch"]):
                    image, distance, labels = batch(train_gpu, ids)
                    image, labels = augment(image, labels)
                    optimizer.zero_grad(set_to_none=True)
                    logits = net(image, distance if uses_us else None)
                    loss = F.cross_entropy(logits, labels, weight=weights)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 5.)
                    optimizer.step()
                    loss_sum += loss.detach() * len(ids)
                augmentation_rng = torch.cuda.get_rng_state()
                logits = predict(net, val_gpu)
                score = previous.metrics(va[1], logits[:, :3].argmax(1))["fwd_left_mean_recall"]
                loss_value = float(loss_sum / len(tr[1]))
                assert np.isfinite(loss_value)
                history.append(dict(epoch=epoch, loss=loss_value, val_bacc=score))
                if score > best:
                    best, best_epoch, best_logits = score, epoch, logits
                    best_weights = {key: tensor.detach().cpu().clone() for key, tensor in net.state_dict().items()}
                    torch.save(best_weights, OUT/f"{tag}_best.pt")
                previous.write_json(OUT/f"{tag}_history.json", history)
                print(f"{tag} {epoch}/{args.epochs}: {score:.3f}% (best {best:.3f}%), {time.perf_counter()-start:.1f}s", flush=True)
                if epoch == 1 or epoch % 10 == 0:
                    update(f"{progress} · Training {tag} · {epoch}/{args.epochs} epochs. Best validation FWD/LEFT recall {best:.2f}%. "
                           f"Completed {completed_before+len(completed)}/{total_runs} overall; current stack {list(completed)}.\n\nArtifacts and log: `{OUT.relative_to(ROOT)}/`.")
            net.load_state_dict(best_weights)
            variants = {"paired" if uses_us else "rgb": best_logits}
            if uses_us:
                # Rotate randomly ordered lap blocks by half the validation set. Each donor is from another lap.
                lap_array = np.array([item[0] for item in va[2]])
                lap_order = np.random.default_rng(20261210).permutation(val)
                order = np.concatenate([np.flatnonzero(lap_array == name) for name in lap_order])
                permutation = np.empty_like(order)
                permutation[order] = np.roll(order, len(order)//2)
                assert all(va[2][i][0] != va[2][j][0] for i,j in enumerate(permutation))
                variants["shuffled"] = predict(net,val_gpu,val_gpu[2][permutation])
                variants["fixed"] = predict(net,val_gpu,torch.full_like(val_gpu[2], float(np.median(tw[2][:,-1]))))
            artifact, metadata = export(net, tag, best_epoch, cfg, best, vw, best_logits, env)
            np.savez_compressed(OUT/f"{tag}_predictions.npz", **variants)
            result = dict(epoch=best_epoch, epoch_budget=args.epochs, score=best, artifact=artifact,
                          validation=metadata["onnx_validation"], seconds=time.perf_counter()-start)
            previous.write_json(result_path,result)
            completed[tag] = result
            update(f"{progress} · Finished {tag}, selected epoch {best_epoch}, validation FWD/LEFT BACC {best:.2f}%. "
                   f"Export `{artifact}`. Finished {completed_before+len(completed)}/{total_runs}.\n\nFull validation and Pi handoff checks follow training.")
    assert all(previous.sha(SNAP/e["path"]) == e["sha256"] for e in json.loads((SNAP/"manifest.json").read_text()))
    previous.write_json(OUT/"training_results.json",completed)


if __name__ == "__main__":
    main()
