"""Train only the four semantic slots on frozen History embeddings."""

import argparse
import copy
import fcntl
import json
import time
from itertools import count
from pathlib import Path

import numpy as np
import torch
from autoencoders import load_model
from autoencoders.data.base import TensorSpec
from autoencoders.training import TrainingConfig

from encode import address, invert

STAGES = ["H", "P1", "P2", "P3"]
BASE = Path("runs/llama3")
BATCH = 2048
K = 256


def settings(kind, recipe):
    reset = recipe == "ema-reset"
    return dict(
        latent_dim=32,
        codebook_size=K,
        reconstruction_loss="mse",
        encoder="mlp",
        encoder_config={"hidden_dims": [2048, 1024, 256, 64], "activation": "relu"},
        decoder="mlp",
        decoder_config={"hidden_dims": [256, 1024, 2048, 4096], "activation": "relu"},
        kmeans_init=True,
        kmeans_iters=100,
        commitment_weight=0.25,
        codebook_weight=1.0,
        use_ema_codebook=True,
        ema_decay=0.95 if reset else 0.99,
        ema_epsilon=1e-5,
        dead_code_reset=reset,
        dead_code_threshold=0,
        assignment_strategy="nearest" if reset else "sinkhorn",
        sinkhorn_epsilon=[0.0, 0.0, 0.0, 0.0 if reset else 0.003],
        sinkhorn_iters=50,
        **({"num_codebooks": 4} if kind == "pqvae" else {"num_quantizers": 4}),
    )


def make(kind, config):
    model = load_model(kind, sample_spec=TensorSpec(shape=(4096,)), **config)
    modules = [
        model.encoder,
        model.encoder_to_core_projection,
        model.core_to_decoder_projection,
        model.decoder,
    ]
    widths = [4096]
    for module in modules:
        for layer in module.modules():
            if isinstance(layer, torch.nn.Linear):
                assert widths[-1] == layer.in_features
                widths.append(layer.out_features)
    assert widths == [4096, 2048, 1024, 256, 64, 32, 64, 256, 1024, 2048, 4096], widths
    return model


def packed(codes):
    return np.ascontiguousarray(codes, dtype=np.uint8).view("<u4").ravel()


def health(codes):
    n = len(codes)
    _, sizes = np.unique(packed(codes), return_counts=True)
    freq = np.array([np.bincount(x, minlength=K) for x in codes.T])
    prob = freq / n
    entropy = -(prob * np.log(prob.clip(min=1e-30))).sum(1)
    return {
        "n": n,
        "active": (freq > 0).sum(1).tolist(),
        "ppl": np.exp(entropy).tolist(),
        "top_share": prob.max(1).tolist(),
        "unique": len(sizes),
        "max_bucket": int(sizes.max()),
        "coll": (n - len(sizes)) / n,
        "shared": int(sizes[sizes > 1].sum()) / n,
    }


@torch.no_grad()
def score(model, x):
    # Deterministic nearest-neighbor export, independent of Sinkhorn batch composition.
    prev = model.config.assignment_strategy
    model.eval()
    model.config.assignment_strategy = "nearest"
    pieces = []
    acc = torch.zeros(2, device=x.device, dtype=torch.float64)
    try:
        for part in x.split(BATCH):
            out = model(part, return_dict=True)
            pieces.append(out.codebook_indices)
            acc += torch.stack((out.loss, out.reconstruction_loss)).double() * len(part)
        loss, mse = (acc / len(x)).tolist()
        if not np.isfinite([loss, mse]).all():
            raise ValueError("nonfinite validation")
        digits = torch.cat(pieces).byte().cpu().numpy()
        return digits, {"loss": loss, "mse": mse, **health(digits)}
    finally:
        model.config.assignment_strategy = prev


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def finalize(folder, model, best, x, limits, mean, scale):
    results = {}
    for metric, (epoch, record, state) in best.items():
        model.load_state_dict(state)
        save(
            folder / f"{metric}.pt",
            {"epoch": epoch, "model": state, "mean": mean, "scale": scale},
        )
        blocks = []
        stats = {}
        start = 0
        for stage, end in zip(STAGES, limits):
            digits, row = score(model, x[start:end])
            if not start:
                assert np.array_equal(digits, record["digits"])
            else:
                row["overlap_with_old"] = float(
                    np.isin(packed(digits), packed(np.concatenate(blocks))).mean()
                )
            blocks.append(digits)
            all_codes = np.concatenate(blocks)
            stats[stage] = {"incoming": row, "catalog": health(all_codes)}
            start = end
        ids = torch.cat([torch.from_numpy(all_codes), address(0, start)], 1)
        assert torch.equal(invert(ids[:, 4:]), torch.arange(start))
        save(folder / f"{metric}-codes.pt", ids)
        results[metric] = {"epoch": epoch, "stages": stats}
    return results


def fit(ds, kind, recipe):
    folder = BASE / ds / kind / recipe
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / ".fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fit_locked(ds, kind, recipe, folder)


def fit_locked(ds, kind, recipe, folder):
    if (folder / "done.json").exists():
        print("Already finished", folder, flush=True)
        return
    src = Path("cache") / ds
    limits = [
        p["items"] for p in json.loads((src / "meta.json").read_text())["periods"]
    ]
    cfg = TrainingConfig(
        epochs=0,
        patience=100,
        save_best_by=["loss", "coll"],
        seed=2024,
        optimizer_name="adamw",
        learning_rate=0.001,
        weight_decay=0.0,
        full_dataset_as_splits=True,
        batch_size=BATCH,
    )
    config = settings(kind, recipe)
    info = {
        "dataset": ds,
        "kind": kind,
        "recipe": recipe,
        "model": config,
        "training": vars(cfg),
        "transform": "History mean and global centered RMS",
        "initialization_items": 8192,
        "selection": "full History, nearest assignment, every epoch",
        "limits": limits,
    }
    (folder / "config.json").write_text(json.dumps(info, indent=2))
    torch.manual_seed(cfg.seed)
    torch.set_float32_matmul_precision("high")
    raw = torch.load(
        src / "llama3/embedding.pt", map_location="cuda", weights_only=True
    )
    n = limits[0]
    assert raw.shape == (limits[-1], 4096)
    mean = raw[:n].mean(0)
    x = raw - mean
    scale = x[:n].square().mean().sqrt().clamp_min(1e-8)
    x.div_(scale)
    train = x[:n]
    model = make(kind, config).cuda().train()
    generator = torch.Generator(device="cuda").manual_seed(cfg.seed)
    init = torch.randperm(n, device="cuda", generator=generator)[:8192]
    print("Initializing", ds, kind, recipe, time.ctime(), flush=True)
    with torch.no_grad():
        model.maybe_initialize_codebooks(
            model.project_to_core(model.encode(train[init]))
        )
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=0.0, fused=True
    )
    best = {}
    last = 0
    start = time.monotonic()
    with (folder / "trace.jsonl").open("w") as f:
        for epoch in count(1):
            model.train()
            order = torch.randperm(n, device="cuda").split(cfg.batch_size)
            total = torch.zeros((), device="cuda")
            for i, idx in enumerate(order):
                opt.zero_grad(set_to_none=True)
                out = model(
                    train[idx], return_dict=True, is_last_train_step=i == len(order) - 1
                )
                out.loss.backward()
                opt.step()
                total += out.loss.detach() * len(idx)
            digits, row = score(model, train)
            row.update(
                epoch=epoch,
                train_loss=float(total / n),
                seconds=time.monotonic() - start,
            )
            for metric in cfg.save_best_by:
                if metric not in best or row[metric] < best[metric][1][metric]:
                    last = epoch
                    best[metric] = (
                        epoch,
                        {**row, "digits": digits},
                        copy.deepcopy(model.state_dict()),
                    )
            row["best"] = {k: v[0] for k, v in best.items()}
            print(json.dumps(row), file=f, flush=True)
            if epoch == 1 or epoch % 50 == 0:
                print(
                    epoch,
                    round(row["loss"], 6),
                    round(row["coll"], 5),
                    row["active"],
                    row["best"],
                    round(row["seconds"], 1),
                    flush=True,
                )
            if epoch - last >= cfg.patience:
                break
    result = finalize(folder, model, best, x, limits, mean, scale)
    summary = {"config": info, "stop_epoch": epoch, "checkpoints": result}
    (folder / "done.json").write_text(json.dumps(summary, indent=2))
    print("DONE", ds, kind, recipe, epoch, row["best"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["mind", "beauty"])
    ap.add_argument("kind", choices=["pqvae", "rqvae"])
    ap.add_argument("recipe", choices=["sinkhorn", "ema-reset"])
    args = ap.parse_args()
    fit(args.dataset, args.kind, args.recipe)
