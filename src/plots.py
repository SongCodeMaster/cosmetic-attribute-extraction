"""결과 CSV로 그래프 4개를 그린다 (results/figures)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

RES = Path("results")
FIG = RES / "figures"
for f in font_manager.findSystemFonts():
    if "NotoSansCJK" in f or "NotoSansKR" in f or "Nanum" in f:
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()
        break
plt.rcParams["axes.unicode_minus"] = False
INK, MUTED, A, B, C = "#1f2328", "#6e7781", "#2f6fdf", "#e0823d", "#3a9e6f"


def rows(name):
    p = RES / name
    return list(csv.DictReader(open(p, encoding="utf-8-sig"))) if p.exists() else []


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED)


def track_a(name="track_a.csv", out="track_a.png", subset="both_labels"):
    rs = [r for r in rows(name) if r.get("subset", subset) == subset]
    if not rs:
        return
    fields = ["purpose", "form", "volume_value", "volume_unit", "quantity"]
    fig, ax = plt.subplots(figsize=(8, 4))
    w = 0.8 / len(rs)
    for i, r in enumerate(rs):
        ax.bar([j + i * w for j in range(len(fields))], [float(r[f"f1_{f}"]) for f in fields], w, label=r["method"])
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(fields))], fields)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    style(ax, "트랙 A: 용도·제형이 둘 다 있는 상품명 89개, 필드별 F1")
    fig.tight_layout()
    fig.savefig(FIG / out, dpi=200)


def track_b():
    rs = rows("track_b.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for r, col in zip(rs, (MUTED, A, B)):
        x, y = max(float(r["cost_per_1000_usd"]), 0.01), float(r["f1"])
        ax.errorbar(x, y, yerr=[[y - float(r["f1_ci_low"])], [float(r["f1_ci_high"]) - y]], fmt="o", color=col, capsize=4)
        ax.annotate(f'{r["method"]}{" ($0, 0.01에 표시)" if x == 0.01 else ""}\n감성 {float(r["polarity_acc_joint"]):.2f}', (x, y), xytext=(8, -4),
                    textcoords="offset points", fontsize=9, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("리뷰 1,000건당 비용 (USD, 로그)")
    ax.set_ylabel("속성 탐지 F1 (95% 구간)")
    style(ax, "트랙 B: 비용 대비 정확도")
    fig.tight_layout()
    fig.savefig(FIG / "track_b.png", dpi=200)


def track_b_attr():
    rs = rows("track_b_attr.csv")
    by = {}
    for r in rs:
        by.setdefault(r["attr"], {"n": int(r["gold_n"])})[r["method"]] = float(r["f1"])
    items = [(k, v) for k, v in sorted(by.items(), key=lambda kv: -kv[1]["n"]) if v["n"] >= 20]
    fig, ax = plt.subplots(figsize=(8, 5))
    ys = range(len(items))
    for m, col, off in (("rule", MUTED, -0.25), ("haiku_json", A, 0), ("sonnet_json", B, 0.25)):
        ax.barh([y + off for y in ys], [v[m] for _, v in items], 0.25, color=col, label=m)
    ax.set_yticks(list(ys), [f'{k} ({v["n"]})' for k, v in items])
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    style(ax, "트랙 B: 속성별 F1 (정답 20건 이상)")
    fig.tight_layout()
    fig.savefig(FIG / "track_b_attr.png", dpi=200)


def track_c():
    rs = rows("track_c.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    names = ["리뷰마다 추출 후 집계", "묶음 한 번 호출"]
    axes[0].bar(names, [float(r["agreement"]) for r in rs], color=[A, B])
    axes[0].set_ylim(0, 1)
    style(axes[0], "상품 단위 판정 일치율")
    axes[1].bar(names, [float(r["cost_per_1000_products_usd"]) for r in rs], color=[A, B])
    style(axes[1], "상품 1,000개당 비용 (USD)")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "track_c.png", dpi=200)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    track_a()
    track_b()
    track_b_attr()
    track_c()
    print(sorted(p.name for p in FIG.iterdir()))
