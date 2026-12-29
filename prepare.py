"""Make four chronological windows. No item may be ranked before its first exposure."""

import ast
import gzip
import json
import os
import sys
from collections import defaultdict
from datetime import UTC, datetime
from itertools import groupby
from pathlib import Path

DATA = Path(os.getenv("ITEMSCALE_DATA", "~/Data")).expanduser().resolve()
WINDOW = 20


def mind(folder):
    text, histories, events = {}, {}, []
    for line in (folder / "news.tsv").open():
        key, cat, sub, title, summary, *_ = line.split("\t")
        text[key] = f"{cat} {sub} {title} {summary}"
    for line in (folder / "behaviors.tsv").open():
        _, user, stamp, past, shown = line.split("\t")
        if histories.setdefault(user, past.split()) != past.split():
            raise ValueError("MIND expects fixed pre-log histories")
        t = datetime.strptime(stamp, "%m/%d/%Y %I:%M:%S %p")
        slate = [part.rsplit("-", 1) for part in shown.split()]
        assert all(y in ("0", "1") for _, y in slate)
        events.append(
            (t, user, [k for k, _ in slate], [k for k, y in slate if y == "1"])
        )
    dates = sorted({t.date() for t, *_ in events})
    assert len(dates) == 6
    return text, histories, events, [str(dates[i]) for i in (0, 2, 4)]


def beauty(folder):
    events, text, items = [], {}, set()
    with gzip.open(folder / "reviews_Beauty_5.json.gz", "rt") as source:
        for line in source:
            r = json.loads(line)
            key = r["asin"]
            items.add(key)
            t = datetime.fromtimestamp(r["unixReviewTime"], UTC)
            events.append((t, r["reviewerID"], [key], [key]))
    with gzip.open(folder / "meta_Beauty.json.gz", "rt") as source:
        for line in source:
            r = ast.literal_eval(line)
            if r["asin"] in items:
                cats = " ".join((r.get("categories") or [[]])[0])
                text[r["asin"]] = " ".join(
                    [
                        cats,
                        r.get("brand", ""),
                        r.get("title", ""),
                        r.get("description", "")[:300],
                    ]
                )
    times = sorted(t.date() for t, *_ in events)
    return text, {}, events, [str(times[len(times) * i // 10]) for i in (7, 8, 9)]


def build(text, histories, events, cuts, out, *, timestamps=None):
    # Rows [past (right padded, -1), target, available catalog size, user, group].
    # A group contains simultaneous positives sharing the same prefix.
    ids, users = {}, {}
    seq = defaultdict(list)
    out.mkdir(exist_ok=True, parents=True)
    files = [(out / f"{i}.tsv").open("w") for i in range(4)]
    info = [{"targets": 0, "skipped": 0, "positives": 0, "items": 0} for _ in files]
    group = 0

    def add(u, keys, period):
        nonlocal group
        if not keys:
            return
        group += 1
        past = seq[u][-WINDOW:]
        uid = users.setdefault(u, len(users))
        for k in keys:
            info[period]["positives"] += 1
            if past:
                print(
                    *past,
                    *([-1] * (WINDOW - len(past))),
                    ids[k],
                    len(ids),
                    uid,
                    group,
                    sep="\t",
                    file=files[period],
                )
                info[period]["targets"] += 1
            else:
                info[period]["skipped"] += 1
        seq[u].extend(ids[k] for k in keys)

    # Initial click histories have relative order only, all are known at H.
    for key in sorted({k for s in histories.values() for k in s}):
        ids[key] = len(ids)
    for user, past in histories.items():
        for key in past:
            add(user, [key], 0)
    info[0]["items"] = len(ids)
    for t, block in groupby(sorted(events, key=lambda e: e[0]), key=lambda e: e[0]):
        block = list(block)
        p = sum(str(t.date()) >= c for c in cuts)
        # Use exposures, never click labels, to admit MIND candidates.
        for key in sorted({k for _, _, slate, _ in block for k in slate}):
            ids.setdefault(key, len(ids))
        clicks = defaultdict(list)
        for _, user, _, keys in block:
            clicks[user].extend(keys)
        before = info[p]["targets"]
        for u, keys in clicks.items():
            add(u, keys, p)
        if timestamps is not None and p:
            timestamps[p].extend([t] * (info[p]["targets"] - before))
        info[p]["items"] = len(ids)
    for f in files:
        f.close()
    assert all(r["targets"] > 0 for r in info)
    meta = {
        "starts": cuts,
        "periods": info,
        "users": len(users),
        "missing_text": len(ids.keys() - text.keys()),
        "window": WINDOW,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    with (out / "catalog.jsonl").open("w") as f:
        for k in ids:
            print(json.dumps([k, text.get(k, "unknown")]), file=f)
    print(out, meta, flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["mind", "beauty"]:
        loader, path = {
            "mind": (mind, DATA / "MIND/train"),
            "beauty": (beauty, DATA / "Amazon"),
        }[name]
        build(*loader(path), Path("cache") / name)
