"""결과 CSV로 그래프 4개를 그린다 (results/figures)."""
from __future__ import annotations

import csv
import json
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


KO = {a["key"]: a["ko"] for a in json.load(open("schema/schema_v1.json", encoding="utf-8"))["attributes"]}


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
    ax.set_yticks(list(ys), [f'{KO.get(k, k)} ({v["n"]})' for k, v in items])
    ax.invert_yaxis()
    ax.legend(["키워드 규칙", "Haiku", "Sonnet"], frameon=False, fontsize=8, loc="upper center",
              bbox_to_anchor=(0.5, -0.08), ncol=3)
    ax.set_xlim(0, 1)
    style(ax, "리뷰 읽기: 속성별 F1 (괄호는 정답 개수, 20건 이상만)")
    fig.tight_layout()
    fig.savefig(FIG / "track_b_attr.png", dpi=200)


def catalog_card(product: str, out="catalog_example.png", top=8):
    """catalog.json의 상품 하나를 카드 모양으로 그린다. 판정은 aggregate.judge와 같은 기준."""
    import yaml
    from src.aggregate import judge
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))["judge"]
    item = next(x for x in json.load(open(RES / "catalog.json", encoding="utf-8")) if x["product_name"] == product)
    pa = item["product_attributes"]
    attrs = sorted(item["perceived_attributes"].items(), key=lambda kv: -sum(kv[1].values()))[:top]
    fig = plt.figure(figsize=(8, 5.2))
    fig.text(0.04, 0.94, item["product_name"], fontsize=14, color=INK, weight="bold")
    unit = f'{pa["volume_value"]}{pa["volume_unit"]}' if pa["volume_value"] is not None else "-"
    qty = f'{pa["quantity"]}개' if pa["quantity"] else "-"
    chips = f'용도 {pa["purpose"] or "-"}   ·   제형 {pa["form"] or "-"}   ·   용량 {unit}   ·   수량 {qty}   ·   리뷰 {item["review_count"]}건'
    fig.text(0.04, 0.885, chips, fontsize=10, color=MUTED)
    fig.text(0.04, 0.83, "제품 속성: 상품명에서 정규식으로   |   체감 속성: 리뷰마다 Haiku로 읽어 개수로 합산", fontsize=8.5, color=MUTED)
    ax = fig.add_axes([0.2, 0.16, 0.6, 0.6])
    names = [KO.get(k, k) for k, _ in attrs]
    ys = range(len(attrs))
    left = [0] * len(attrs)
    for lab, col, txt in (("positive", A, "긍정"), ("neutral", "#c9ced6", "중립"), ("negative", B, "부정")):
        vals = [c[lab] for _, c in attrs]
        ax.barh(list(ys), vals, left=left, color=col, label=txt, height=0.6)
        left = [l + v for l, v in zip(left, vals)]
    ax.set_yticks(list(ys), names)
    ax.invert_yaxis()
    ax.tick_params(colors=MUTED)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    lab_ko = {"positive": "좋음", "negative": "나쁨", "conflict": "의견 갈림", None: "판정 안 함"}
    for y, (_, c) in zip(ys, attrs):
        v = judge(c, cfg)
        fig_x = max(left) * 1.03
        ax.text(fig_x, y, lab_ko[v], va="center", fontsize=9,
                color={"positive": A, "negative": B}.get(v, MUTED), weight="bold" if v in ("positive", "negative") else None)
    ax.set_xlim(0, max(left) * 1.2)
    ax.text(max(left) * 1.03, -0.9, "판정", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=3)
    fig.savefig(FIG / out, dpi=200)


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
    catalog_card("OO 카** 클래식 핸드 앤 네일크림 100ml 1개")
    track_b()
    track_b_attr()
    track_c()
    print(sorted(p.name for p in FIG.iterdir()))
