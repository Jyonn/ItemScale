"""Render an offline SVG from the audited codebook CSV. Standard library only."""

import csv
from html import escape
from math import ceil
from pathlib import Path

ROOT = Path("results/llama3")
INK = "#192e42"
MUTED = "#536579"
TEAL = "#117964"
RUST = "#a34422"


def render():
    with (ROOT / "metrics.csv").open() as f:
        rows = list(csv.DictReader(f))
    limit = max(5, 5 * ceil(max(float(row["shared"]) for row in rows) * 20))
    labels = {"mind": "MIND", "beauty": "Beauty"}
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="994" viewBox="0 0 1140 994">',
        '<rect width="1140" height="994" fill="#ffffff"/>',
        '<g font-family="Inter, Arial, PingFang SC, Microsoft YaHei, sans-serif" style="font-variant-numeric:tabular-nums">',
    ]

    def text(x, y, s, size=15, fill=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, h, c, r=3):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}" rx="{r}"/>'
        )

    text(28, 42, "四位语义码的利用率与碰撞", 27, weight=600)
    text(
        28,
        73,
        "Llama 3 8B   /   四个独立码本，每个 256 个码字   /   两种检查点均由 History 选出",
        16,
        MUTED,
    )
    for index, (ds, title) in enumerate(labels.items()):
        top = 110 + index * 400
        counts = {r["window"]: int(r["items"]) for r in rows if r["dataset"] == ds}
        text(
            28,
            top + 10,
            f"{title} · {counts['H']:,} → {counts['P3']:,}",
            20,
            weight=600,
        )
        text(358, top + 10, "History 有效码字数", 16, TEAL, 600)
        text(694, top + 10, "碰撞率 coll", 16, INK, 600)
        text(924, top + 10, "共享率", 16, RUST, 600)
        for col, name in zip(
            [28, 131, 241, 308, 382, 456, 530, 604, 694, 798, 924, 1028],
            [
                "模型",
                "配方",
                "选点",
                "轮次",
                "第 1 位",
                "第 2 位",
                "第 3 位",
                "第 4 位",
                "History",
                "P3 期末",
                "History",
                "P3 期末",
            ],
        ):
            text(
                col,
                top + 40,
                name,
                14,
                MUTED,
                anchor="middle" if 300 <= col < 680 else "start",
            )
        histories = [r for r in rows if r["dataset"] == ds and r["window"] == "H"]
        assert len(histories) == 8
        for j, row in enumerate(histories):
            after = next(
                r
                for r in rows
                if r["window"] == "P3"
                and all(
                    r[k] == row[k] for k in ("dataset", "kind", "recipe", "selected_by")
                )
            )
            y = top + 65 + j * 39
            if j % 2 == 0:
                rect(28, y - 17, 1084, 1, "#dce3e9", 0)
                text(28, y + 9, row["kind"][:2].upper() + "-VAE", 15, weight=600)
                text(
                    131,
                    y + 9,
                    "Sinkhorn" if row["recipe"] == "sinkhorn" else "EMA 重置",
                )
            text(241, y + 9, row["selected_by"])
            text(308, y + 9, row["epoch"], 14, anchor="middle")
            for l in range(1, 5):
                x = 382 + (l - 1) * 74
                v = float(row[f"ppl{l}"])
                rgb = [round(244 + (a - 244) * (v / 256) ** 0.8) for a in (11, 107, 91)]
                color = "rgb(" + ",".join(map(str, rgb)) + ")"
                rect(x - 34, y - 13, 68, 33, color)
                text(
                    x,
                    y + 9,
                    f"{v:.1f}",
                    15,
                    "white" if v >= 145 else INK,
                    500,
                    "middle",
                )
            for x, r in [(694, row), (798, after)]:
                for dx, key, color in [(0, "coll", INK), (230, "shared", RUST)]:
                    p = float(r[key]) * 100
                    assert 0 <= p <= limit
                    rect(x + dx, y + 14, 80, 4, "#eee7e2", 2)
                    rect(x + dx, y + 14, 80 * p / limit, 4, color, 1)
                    text(x + dx, y + 6, f"{p:.2f}%", 16, color, 600)
    text(
        28, 935, "绿色越深，使用越均匀。有效码字数按困惑度计算，最高为 256。", 15, TEAL
    )
    text(
        28,
        964,
        f"条形刻度为 0% 到 {limit}%。若 3 件商品共用同一组四位语义码，碰撞率计 2 件，共享率计 3 件。",
        15,
        RUST,
    )
    svg.append("</g></svg>")
    (ROOT / "codebooks.svg").write_text("\n".join(svg) + "\n")


if __name__ == "__main__":
    render()
