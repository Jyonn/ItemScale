"""Read-only window statistics over raw positives, cached examples and saved ranks."""

import csv
import gzip
import json
from collections import defaultdict
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from prepare import DATA, mind
from report import paired

NAMES = ["H", "P1", "P2", "P3"]
DEST = Path("results/windows")
MODELS = ["pq", "rq", "atomic"]


def share(counts, k):
    return float(np.sort(counts)[-k:].sum() / max(1, counts.sum()))


def head(freq):
    return set(np.argsort(-freq, kind="stable")[:100])


def inventory(ds, root, meta):
    # Recover positives including users' first groups, which are absent in TSV.
    ids = {
        json.loads(line)[0]: i for i, line in enumerate((root / "catalog.jsonl").open())
    }
    visits = [defaultdict(int) for _ in NAMES]
    audience = [set() for _ in NAMES]
    cnt = np.zeros((4, len(ids)), dtype=np.int64)
    shown = np.zeros_like(cnt)
    catalog_end = np.array([r["items"] for r in meta["periods"]])
    distinct_days = [set() for _ in NAMES]
    timestamps = [defaultdict(int) for _ in NAMES]
    if ds == "mind":
        _, hist, events, cuts = mind(DATA / "MIND/train")
        assert cuts == meta["starts"]
        for u, seq in hist.items():
            if seq:
                visits[0][u] = len(seq)
                audience[0].add(u)
            for item in seq:
                cnt[0, ids[item]] += 1
    else:
        events = []
        with gzip.open(DATA / "Amazon/reviews_Beauty_5.json.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                t = datetime.fromtimestamp(r["unixReviewTime"], UTC)
                events.append((t, r["reviewerID"], [r["asin"]], [r["asin"]]))
    for t, block in groupby(
        sorted(events, key=lambda row: row[0]), key=lambda row: row[0]
    ):
        day = str(t.date())
        p = sum(cut <= day for cut in meta["starts"])
        distinct_days[p].add(day)
        for _, u, slate, clicks in block:
            audience[p].add(u)
            for item in slate:
                shown[p, ids[item]] += 1
            if clicks:
                visits[p][u] += len(clicks)
                timestamps[p][u, t] += len(clicks)
            for item in clicks:
                cnt[p, ids[item]] += 1
    for p, period in enumerate(meta["periods"]):
        assert cnt[p].sum() == period["positives"]
        visible = (shown[: p + 1].sum(0) + cnt[: p + 1].sum(0)) > 0
        assert np.array_equal(visible, np.arange(len(ids)) < period["items"])
    return cnt, visits, distinct_days, timestamps, shown, audience, catalog_end


def summarize(ds):
    root = Path("cache") / ds
    meta = json.loads((root / "meta.json").read_text())
    raw, visits, days, timestamps, shown, audience, limits = inventory(ds, root, meta)
    n = limits[-1]
    users = [set(d) for d in visits]
    enc = {
        m: torch.load(root / f"{m}.pt", weights_only=True)
        .numpy()[:, :4]
        .astype(np.int64)
        for m in MODELS[:2]
    }
    rows = defaultdict(list)

    def log(table, **values):
        rows[table].append(dict(dataset=ds, period=NAMES[p], **values))

    keys = [json.loads(line)[0] for line in (root / "catalog.jsonl").open()]
    target_freq = np.zeros_like(raw)
    for p, period in enumerate(meta["periods"]):
        a = np.loadtxt(root / f"{p}.tsv", dtype=np.int32, ndmin=2)
        w = meta["window"]
        assert a.shape == (period["targets"], w + 4)
        past = a[:, :w]
        y, avail, uid, _ = a[:, w:].T
        target_freq[p] = np.bincount(y, minlength=n)
        assert (target_freq[p] <= raw[p]).all()
        old = limits[p - 1] if p else 0
        curr = raw[p]
        active = int((curr > 0).sum())
        prev_users = set.union(set(), *users[:p])
        prev_click = raw[:p].sum(0)
        prev_target = target_freq[:p].sum(0)
        length = (past >= 0).sum(1)
        new = y >= old
        hist_item = past[np.arange(len(y)), length - 1]
        freq = np.array(list(visits[p].values()))
        groups = np.array(list(timestamps[p].values()))
        log(
            "overview",
            date_first=min(days[p], default=""),
            date_last=max(days[p], default=""),
            audience=len(audience[p]),
            users=len(users[p]),
            first_users=len(users[p] - prev_users),
            users_overlapping_previous=len(users[p] & users[p - 1]) if p else 0,
            returning_event_share=sum(visits[p][u] for u in users[p] & prev_users)
            / curr.sum(),
            median_user_events=np.median(freq),
            p90_user_events=np.percentile(freq, 90),
            positives=curr.sum(),
            targets=len(y),
            skipped=period["skipped"],
            target_users=len(np.unique(uid)),
            simultaneous_share=(groups[groups > 1].sum() / curr.sum())
            if len(groups)
            else "",
            catalog=limits[p],
            added=limits[p] - old,
            active=active,
            active_fraction=active / limits[p],
            active_new=(curr[old:] > 0).sum(),
            new_raw=curr[old:].sum(),
            new_targets=new.sum(),
            no_prev_label_share=(prev_target[y] == 0).mean(),
            no_prev_positive_share=(prev_click[y] == 0).mean(),
            fresh_history_share=((past >= old).any(1)).mean(),
            recent_targets_in_history=np.where(
                past >= 0, target_freq[p - 1, past] > 0, False
            )
            .any(1)
            .mean()
            if p
            else "",
            new_target_share=new.mean(),
            one_event_items=(curr == 1).sum(),
            top1_share=share(curr, 1),
            top100_share=share(curr, 100),
            top1pct_active_share=share(curr, int(np.ceil(active * 0.01))),
            median_prefix=np.median(length),
            full_prefix_share=(length == w).mean(),
            repeat_in_prefix=(past == y[:, None]).any(1).mean(),
            last_item_current_catalog=(hist_item >= old).mean(),
            first_time_target_items=((target_freq[p] > 0) & (prev_target == 0)).sum(),
            effective_targets=1 / np.square(target_freq[p] / len(y)).sum(),
            mean_candidates=avail.mean(),
            random_recall10=np.minimum(1, 10 / avail).mean(),
            exposure_slots=shown[p].sum() if ds == "mind" and p else "",
        )
        for q in range(p):
            common = users[q] & users[p]
            both = (curr > 0) & (raw[q] > 0)
            log(
                "overlap",
                prior=NAMES[q],
                common_users=len(common),
                retained_users=len(common) / len(users[q]),
                current_users_from_prior=len(common) / len(users[p]),
                common_items=both.sum(),
                retained_items=both.sum() / (raw[q] > 0).sum(),
                prev_item_mass=curr[both].sum() / curr.sum(),
                top100_common=len(head(curr) & head(raw[q])),
                previous_top100_mass=curr[list(head(raw[q]))].sum() / curr.sum(),
                tv_distance=np.abs(curr / curr.sum() - raw[q] / raw[q].sum()).sum() / 2,
            )
        if not p:
            continue
        # Disjoint partitions of the test population.
        cohorts = {
            "new": new,
            "old_unseen": (~new) & (prev_click[y] == 0),
            "old_no_label": (prev_click[y] > 0) & (prev_target[y] == 0),
            "seen_recent": target_freq[p - 1, y] > 0,
            "seen_earlier": (prev_target[y] > 0) & (target_freq[p - 1, y] == 0),
        }
        assert np.all(np.stack(list(cohorts.values())).sum(0) == 1)
        for m, code in enc.items():
            for k in (1, 2, 3, 4):
                token = code[:, :k] @ (256 ** np.arange(k - 1, -1, -1))
                supported = np.isin(token, token[prev_target > 0])
                active_new = np.arange(old, limits[p])
                independent = np.stack(
                    [np.isin(col, col[prev_target > 0]) for col in code.T]
                ).all(0)
                log(
                    "semantic",
                    model=m,
                    prefix=k,
                    added_supported=supported[active_new].mean(),
                    new_supported=supported[y[new]].mean(),
                    all_supported=supported[y].mean(),
                    all_four_slots_supported=independent[y[new]].mean(),
                )
                if k == 4:
                    cohorts[m + "_shared"] = new & supported[y]
                    cohorts[m + "_unique"] = new & ~supported[y]
        pq_leader = None
        for m in MODELS:
            folder = Path("runs") / ds / "2026" / m
            variants = ["base"] if p == 1 else ["ft", "retrain", "frozen"]
            ranks = {v: np.load(folder / f"p{p}-{v}.npy") for v in variants}
            primary = ranks[variants[0]]
            assert len(y) == len(primary)
            if m == "pq":
                pq_new_hits = np.bincount(y[new & (primary <= 10)], minlength=n)
                if pq_new_hits.max() > 0:
                    pq_leader = np.argmax(pq_new_hits)
            if pq_leader is not None:
                retained = y != pq_leader
                for mode, r in ranks.items():
                    ndcg = (r <= 10) / np.log2(1 + r)
                    log(
                        "sensitivity",
                        model=m,
                        strategy=mode,
                        leader=keys[pq_leader],
                        leader_targets=(~retained).sum(),
                        leader_users=len(np.unique(uid[~retained])),
                        leader_hits=(r[~retained] <= 10).sum(),
                        new_hits_without=(r[new & retained] <= 10).sum(),
                        all_ndcg=ndcg.mean(),
                        all_without=ndcg[retained].mean(),
                        new_ndcg=ndcg[new].mean(),
                        new_without=ndcg[new & retained].mean(),
                    )
            if p > 1:
                effect = (primary <= 10) / np.log2(1 + primary) - (
                    ranks["retrain"] <= 10
                ) / np.log2(1 + ranks["retrain"])
                per_item = np.bincount(y, weights=effect, minlength=n)
                after_removal = (
                    100 * (effect.sum() - per_item) / (len(y) - target_freq[p])
                )
                log(
                    "influence",
                    model=m,
                    delta_pp=100 * effect.mean(),
                    min_excluding_one_pp=after_removal.min(),
                    max_excluding_one_pp=after_removal.max(),
                    items_reversing_sign=((after_removal * effect.mean()) < 0).sum(),
                    item_equal_delta_pp=100
                    * np.mean(
                        per_item[target_freq[p] > 0]
                        / target_freq[p, target_freq[p] > 0]
                    ),
                )
            for segment, sel in {"all": np.ones(len(y), bool), **cohorts}.items():
                if segment.startswith(("pq_", "rq_")) and not segment.startswith(
                    m + "_"
                ):
                    continue
                if not sel.any():
                    continue
                sub = y[sel]
                hits = np.bincount(sub[primary[sel] <= 10], minlength=n)
                counts = np.bincount(sub, minlength=n)
                metrics = {}
                for v, r in ranks.items():
                    value = (r[sel] <= 10) / np.log2(1 + r[sel])
                    metrics[v] = value.mean()
                gain = lo = hi = contribution = ""
                if p > 1:
                    if np.unique(uid[sel]).size > 1:
                        gain, lo, hi = paired(
                            primary[sel], ranks["retrain"][sel], uid[sel]
                        )
                    else:
                        gain = 100 * (metrics["ft"] - metrics["retrain"])
                    contribution = (
                        100 * sel.mean() * (metrics["ft"] - metrics["retrain"])
                    )
                log(
                    "cohorts",
                    model=m,
                    group=segment,
                    targets=len(sub),
                    fraction=sel.mean(),
                    distinct_targets=len(np.unique(sub)),
                    hits=hits.sum(),
                    hit_items=(hits > 0).sum(),
                    hit_top1=hits.max(),
                    hit_top5_share=share(hits, 5) if hits.sum() else "",
                    recall10=hits.sum() / len(sub),
                    item_mean_recall10=np.mean(hits[counts > 0] / counts[counts > 0]),
                    rolling_ndcg10=metrics[variants[0]],
                    retrain_ndcg10=metrics.get("retrain", ""),
                    frozen_ndcg10=metrics.get("frozen", ""),
                    delta_pp=gain,
                    lo=lo,
                    hi=hi,
                    contribution_pp=contribution,
                )
    # Exact positive-activity patterns distinguish intermittent and continuous activity.
    user_pattern = defaultdict(int)
    for i, active in enumerate(users):
        for user in active:
            user_pattern[user] |= 1 << i
    item_pattern = (raw > 0).T @ (1 << np.arange(4))
    u_hist = np.bincount(list(user_pattern.values()), minlength=16)
    for code in range(16):
        mask = item_pattern == code
        rows["activity"].append(
            {
                "dataset": ds,
                "active_in": "+".join(
                    name for i, name in enumerate(NAMES) if (1 << i) & code
                )
                or "none",
                "users": u_hist[code],
                "items": mask.sum(),
                "p3_targets": target_freq[-1, mask].sum(),
            }
        )
    return rows


if __name__ == "__main__":
    all_rows = defaultdict(list)
    for dataset in ("mind", "beauty"):
        for key, values in summarize(dataset).items():
            all_rows[key].extend(values)
    DEST.mkdir(exist_ok=True, parents=True)
    for key, values in all_rows.items():
        with (DEST / f"{key}.csv").open("w") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(values)
        print(key, len(values))
