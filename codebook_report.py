"""Audit dual checkpoint selection and recompute frozen exports before aggregating."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from encode import invert
from llama_embed import WEIGHTS, digest
from train_codes import BASE, STAGES, health, make, packed, score


def audit_trace(rows, patience):
    best = {}
    for epoch, row in enumerate(rows, 1):
        assert row["epoch"] == epoch
        for key in ["loss", "coll"]:
            if key not in best or row[key] < best[key][0]:
                best[key] = row[key], epoch
        assert row["best"] == {k: v[1] for k, v in best.items()}
        assert (epoch - max(row["best"].values()) >= patience) == (epoch == len(rows))


def profile(ds, x, limits):
    folder = Path("cache") / ds
    config = json.loads((folder / "llama3/embedding.json").read_text())
    text = [json.loads(line)[1] for line in (folder / "catalog.jsonl").open()]
    assert len(text) == config["items"] == limits[-1] and x.shape == (len(text), 4096)
    assert config["catalog_sha"] == digest(folder / "catalog.jsonl")
    tokenizer = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    assert config["tokenizer_sha256"] == digest(WEIGHTS / "tokenizer.json")
    tokens = tokenizer(text, truncation=True, max_length=config["max_length"])[
        "input_ids"
    ]
    lookup = {}
    token_types = np.array(
        [lookup.setdefault(tuple(tok), len(lookup)) for tok in tokens]
    )
    config["duplicates"] = {}
    # Count byte-identical vectors and exact text duplicates independently.
    array = x.cpu().numpy()
    data = memoryview(array).cast("B")

    def repeated(counts):
        return sum(n for n in counts.values() if n > 1)

    for name, n in zip(STAGES, limits):
        size = array.strides[0]
        vectors = Counter(bytes(data[i * size : (i + 1) * size]) for i in range(n))
        config["duplicates"][name] = {
            "items": n,
            "same_embedding": repeated(vectors),
            "same_tokens": repeated(Counter(token_types[:n])),
            "excess_tokens": n - len(set(token_types[:n])),
            "same_text": repeated(Counter(text[:n])),
        }
        del vectors
    return config, token_types


def check_model(folder, x, limits, report, metric, token_types):
    saved = torch.load(folder / f"{metric}.pt", weights_only=True, map_location="cuda")
    table = torch.load(
        folder / f"{metric}-codes.pt", weights_only=True, map_location="cpu"
    )
    assert table.shape == (len(x), 8) and table.dtype == torch.uint8
    assert torch.equal(invert(table[:, 4:]), torch.arange(len(x)))
    cfg = report["config"]
    model = make(cfg["kind"], cfg["model"]).cuda()
    model.load_state_dict(saved["model"])
    record = report["checkpoints"][metric]
    assert saved["epoch"] == record["epoch"]
    mean = x[: limits[0]].mean(0)
    centered = x - mean
    rms = centered[: limits[0]].square().mean().sqrt().clamp_min(1e-8)
    torch.testing.assert_close(saved["mean"], mean)
    torch.testing.assert_close(saved["scale"], rms)
    norm = centered.div_(rms)
    start = 0
    outputs = []
    for stage, end in zip(STAGES, limits):
        labels = table[:end, :4].numpy()
        check, values = score(model, norm[start:end])
        assert np.array_equal(check, labels[start:]), (folder, metric, stage)
        expected = record["stages"][stage]
        cumulative = health(labels)
        assert cumulative == expected["catalog"]
        assert values["coll"] == expected["incoming"]["coll"]
        assert abs(values["loss"] - expected["incoming"]["loss"]) < 1e-5
        _, inv, counts = np.unique(
            packed(labels), return_inverse=True, return_counts=True
        )
        # A collision is counted as mixed if at least two distinct tokenized
        # inputs share a SID. Other collision buckets contain only duplicates.
        smallest = np.full(len(counts), len(token_types), dtype=np.int64)
        largest = np.zeros_like(smallest)
        np.minimum.at(smallest, inv, token_types[:end])
        np.maximum.at(largest, inv, token_types[:end])
        mixed = int(counts[smallest != largest].sum())
        incoming_shared = (counts[inv[start:]] > 1).mean()
        old_overlap = np.isin(packed(labels[start:]), packed(labels[:start])).mean()
        outputs.append(
            dict(
                dataset=cfg["dataset"],
                kind=cfg["kind"],
                recipe=cfg["recipe"],
                selected_by=metric,
                epoch=record["epoch"],
                stop=report["stop_epoch"],
                window=stage,
                loss=values["loss"],
                mse=values["mse"],
                items=end,
                added=end - start,
                **{
                    k: cumulative[k] for k in ["unique", "max_bucket", "coll", "shared"]
                },
                mixed_token_items=mixed,
                identical_only_items=int(counts[counts > 1].sum()) - mixed,
                added_shared=incoming_shared,
                added_matching_old=old_overlap,
                **{
                    f"{k}{i}": v
                    for k in ["active", "ppl", "top_share"]
                    for i, v in enumerate(cumulative[k], 1)
                },
            )
        )
        start = end
    return outputs


def write_csv(file, rows):
    with file.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def audit(dest):
    torch.set_float32_matmul_precision("high")
    metrics = []
    traces = []
    sources = {}
    config = {}
    for ds in ["mind", "beauty"]:
        root = Path("cache") / ds
        limits = [
            p["items"] for p in json.loads((root / "meta.json").read_text())["periods"]
        ]
        x = torch.load(
            root / "llama3/embedding.pt", weights_only=True, map_location="cuda"
        )
        sources[ds], token_types = profile(ds, x, limits)
        for kind in ["pqvae", "rqvae"]:
            for method in ["sinkhorn", "ema-reset"]:
                folder = BASE / ds / kind / method
                summary = json.loads((folder / "done.json").read_text())
                trace = [
                    json.loads(l)
                    for l in (folder / "trace.jsonl").read_text().splitlines()
                ]
                cfg = summary["config"]
                assert cfg["limits"] == limits and cfg["training"]["epochs"] == 0
                assert (
                    cfg["training"]["patience"] == 100
                    and len(trace) == summary["stop_epoch"]
                )
                audit_trace(trace, 100)
                config[f"{ds}-{kind}-{method}"] = cfg
                for r in trace:
                    traces.append(
                        dict(
                            dataset=ds,
                            kind=kind,
                            recipe=method,
                            **{
                                k: r[k]
                                for k in [
                                    "epoch",
                                    "train_loss",
                                    "loss",
                                    "mse",
                                    "coll",
                                    "shared",
                                ]
                            },
                            **{f"active{i}": v for i, v in enumerate(r["active"], 1)},
                        )
                    )
                for metric in ["loss", "coll"]:
                    rows = check_model(folder, x, limits, summary, metric, token_types)
                    assert rows[0]["epoch"] == trace[-1]["best"][metric]
                    assert (
                        abs(rows[0][metric] - min(row[metric] for row in trace)) < 1e-6
                    )
                    metrics.extend(rows)
                    print(
                        ds,
                        kind,
                        method,
                        metric,
                        rows[0]["epoch"],
                        rows[0]["shared"],
                        flush=True,
                    )
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest / "metrics.csv", metrics)
    write_csv(dest / "trace.csv", traces)
    (dest / "configs.json").write_text(json.dumps(config, indent=2) + "\n")
    (dest / "embedding.json").write_text(json.dumps(sources, indent=2) + "\n")
    print("Passed", len(metrics), "snapshots and", len(traces), "epochs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/llama3"))
    audit(parser.parse_args().output)
