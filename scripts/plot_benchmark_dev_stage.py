# -*- coding: utf-8 -*-
"""
统计两个 benchmark 表中命中化合物的研发状态，输出饼图 + 带命中标记的化合物表。

输入
    results/unsupervised_analysis/Benchmark_Public_PISA_cell/Benchmark_True_Target_Benchmark_Table.csv
    results/unsupervised_analysis/Benchmark_Public_PISA_lysate/Benchmark_True_Target_Benchmark_Table.csv
        表头: Compound, Source   (同一化合物可重复多行，脚本内部去重)
    data/processed/elife-95595-supp1-v1.xlsx
        表头: Compound, Curated Targets, Assayed in cells, Assayed in lysates,
              stage_code, indications

输出
    results/unsupervised_analysis/Benchmark_Public_PISA_cell/dev_stage_pie.png|.pdf
    results/unsupervised_analysis/Benchmark_Public_PISA_lysate/dev_stage_pie.png|.pdf
    data/processed/elife-95595-supp1-v1_annotated.xlsx|.csv
        = 原表 + "targeted hit in cells" / "targeted hit in lysates"  (Yes/No)

用法
    conda activate KG
    cd c:\\work\\KG
    python scripts/plot_benchmark_dev_stage.py
"""

from __future__ import annotations

import argparse
import re
import sys
import unicodedata
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ------------------------------------------------------------------ 路径
# 脚本位于 <root>/scripts/，项目根目录 = 其父目录的父目录，
# 因此从任意工作目录调用都能正确定位
ROOT = Path(__file__).resolve().parents[1]

BENCH = {
    "cells": ROOT / "results/unsupervised_analysis/Benchmark_Public_PISA_cell"
                    / "Benchmark_True_Target_Benchmark_Table.csv",
    "lysates": ROOT / "results/unsupervised_analysis/Benchmark_Public_PISA_lysate"
                      / "Benchmark_True_Target_Benchmark_Table.csv",
}
LABEL = {"cells": "Public PISA cell", "lysates": "Public PISA lysate"}
COMPOUND_XLSX = ROOT / "data/processed/elife-95595-supp1-v1.xlsx"
OUT_DIR = ROOT / "data/processed"

# ------------------------------------------------------------------ 样式
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42,   # 矢量字体保持可编辑，方便投稿时改字号
    "ps.fonttype": 42,
})

# 固定顺序 + 固定配色。颜色必须按类别名查表，不能按"当前图里的第几个扇区"
# 取色 —— 否则 cell 图里没有 approved_device、lysate 图里没有 phase3，
# 两边的色序会整体错位，同一个 stage 在两张图里颜色不同。
STAGE_ORDER = ["approved", "approved_device", "phase3", "phase2", "phase1",
               "preclinical", "tool", "unknown"]
STAGE_COLORS = {
    "approved":        "#1b6ca8",   # 深蓝
    "approved_device": "#4a9bd4",   # 浅蓝
    "phase3":          "#5bb3ba",   # 青
    "phase2":          "#7fc3a9",   # 薄荷绿
    "phase1":          "#f4b942",   # 黄
    "preclinical":     "#c76b8a",   # 玫红
    "tool":            "#e8834a",   # 橙
    "unknown":         "#b0b0b0",   # 灰
}
# 出现表外的新类别时依次取用，保证不与上面重复
FALLBACK = ["#8e6bb5", "#5a8f3d", "#a0522d", "#5a5a5a", "#c94f7c"]


# ------------------------------------------------------------ 名称归一化
def norm(name) -> str:
    """忽略大小写、空格、连字符、括号等排版差异后的匹配键。

    例:  'AZ628'                 == 'AZ 628'
         'CC-401(hydrochloride)' == 'CC-401 (hydrochloride)'
         'Ly2090314'             == 'LY2090314'
    """
    s = unicodedata.normalize("NFKC", str(name)).strip()
    s = re.sub(r"[\u2010-\u2015\u2212]", "-", s)     # 各种花式破折号 → ASCII '-'
    return re.sub(r"[^a-z0-9]", "", s.lower())


# ------------------------------------------------------------------ 读取
def read_benchmark(path: Path) -> pd.DataFrame:
    """返回去重后的化合物表: norm_key / compound_in_bench / n_rows"""
    if not path.exists():
        sys.exit(f"[ERROR] 找不到 benchmark 表: {path}")

    df = pd.read_csv(path)
    if "Compound" not in df.columns:
        sys.exit(f"[ERROR] {path.name} 缺少 'Compound' 列，实际列为 {list(df.columns)}")

    df = df[df["Compound"].notna()].copy()
    df["norm_key"] = df["Compound"].map(norm)
    uniq = (df.groupby("norm_key")
              .agg(compound_in_bench=("Compound", "first"),
                   n_rows=("Compound", "size"))
              .reset_index())

    # 同一化合物在 benchmark 表里出现了不同写法，提示一下便于溯源
    variants = (df.groupby("norm_key")["Compound"].nunique()
                  .loc[lambda s: s > 1])
    if len(variants):
        for k in variants.index:
            forms = sorted(df.loc[df["norm_key"] == k, "Compound"].unique())
            print(f"  [NOTE] 归一化后合并了不同写法: {forms}")

    print(f"  {path.parent.name}: {len(df)} 行 → {len(uniq)} 个 unique 化合物")
    return uniq


def read_compounds() -> pd.DataFrame:
    if not COMPOUND_XLSX.exists():
        sys.exit(f"[ERROR] 找不到化合物表: {COMPOUND_XLSX}")

    df = pd.read_excel(COMPOUND_XLSX)
    for col in ("Compound", "stage_code"):
        if col not in df.columns:
            sys.exit(f"[ERROR] {COMPOUND_XLSX.name} 缺少 '{col}' 列，"
                     f"实际列为 {list(df.columns)}")

    df["norm_key"] = df["Compound"].map(norm)
    df["stage_code"] = df["stage_code"].fillna("unknown").astype(str).str.strip()

    n_unknown = (df["stage_code"] == "unknown").sum()
    if n_unknown:
        print(f"  [WARN] {n_unknown} 个化合物的 stage_code 为空，饼图中归入 'unknown'")

    dups = df.loc[df["norm_key"].duplicated(keep=False), "Compound"].tolist()
    if dups:
        print(f"  [WARN] 化合物表内有归一化后重名的条目: {dups}")

    print(f"  {COMPOUND_XLSX.name}: {len(df)} 个化合物")
    return df


# ------------------------------------------------------------------ 绘图
def _fits_inside(txt, ax, theta1: float, theta2: float, r_max: float = 0.97) -> bool:
    """实测文字包围盒的四个角是否都落在该扇区内。

    不用"占比大于某阈值"这种经验规则，是因为能否放下取决于文字长度、
    字号和扇区角度三者的组合 —— 同样 8% 的扇区，'tool' 放得下，
    'approved_device' 放不下。
    """
    ax.figure.canvas.draw()
    bb = txt.get_window_extent(renderer=ax.figure.canvas.get_renderer())
    inv = ax.transData.inverted()
    for px, py in ((bb.x0, bb.y0), (bb.x1, bb.y0), (bb.x0, bb.y1), (bb.x1, bb.y1)):
        x, y = inv.transform((px, py))
        r = np.hypot(x, y)
        if r > r_max:
            return False
        a = np.rad2deg(np.arctan2(y, x)) % 360
        lo, hi = theta1 % 360, theta2 % 360
        inside = (lo <= a <= hi) if lo <= hi else (a >= lo or a <= hi)
        if not inside:
            return False
    return True


def plot_pie(counts: pd.Series, title: str, out_stem: Path, fs: int = 14):
    """无图例饼图：类别名与化合物个数直接标在扇区内，放不下的用引线标到外侧。"""
    cats = [c for c in STAGE_ORDER if c in counts.index]
    cats += [c for c in counts.index if c not in cats]   # 预设顺序之外的追加在末尾
    counts = counts.reindex(cats)
    # 注意不能写成 STAGE_COLORS.get(c, FALLBACK[...])：dict.get 的默认值是
    # 立即求值的，类别命中表内时也会去算 FALLBACK 索引从而报错
    extra = [c for c in cats if c not in STAGE_COLORS]
    colors = [STAGE_COLORS[c] if c in STAGE_COLORS
              else FALLBACK[extra.index(c) % len(FALLBACK)]
              for c in cats]
    total = int(counts.sum())

    fig, ax = plt.subplots(figsize=(7.0, 6.5), dpi=300)
    wedges, _ = ax.pie(
        counts.values,
        colors=colors,
        startangle=90,
        counterclock=False,
        wedgeprops={"edgecolor": "white", "linewidth": 1.5},
    )

    # 画布范围别留太宽：xlim 越大饼越小，文字相对变宽就塞不进扇区了。
    # ±1.55 是"主要扇区能内标 + 小扇区外标不被裁掉"的折中
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.22, 1.34)

    for w, cat, n in zip(wedges, counts.index, counts.values):
        rad = np.deg2rad((w.theta1 + w.theta2) / 2.0)
        x, y = np.cos(rad), np.sin(rad)
        label = f"{cat}\nn = {int(n)}"

        # 先尝试内标。半径越大扇区弧长越宽，所以放不下时先往外挪一点再试，
        # 都失败才用引线外标 —— 否则 'approved' 会因为字长比 'phase1' 长
        # 而被踢到外面，两个同样大小的扇区标注方式不一致，很难看
        txt = None
        for r in (0.62, 0.72):
            if txt is not None:
                txt.remove()
            txt = ax.text(r * x, r * y, label, ha="center", va="center",
                          fontsize=fs, fontweight="bold", color="white")
            if _fits_inside(txt, ax, w.theta1, w.theta2):
                break
        else:
            txt.remove()
            txt = None

        if txt is None:
            ax.annotate(
                label,
                xy=(0.98 * x, 0.98 * y),
                xytext=(1.22 * x, 1.22 * y),
                ha="left" if x >= 0 else "right", va="center",
                fontsize=fs - 1, fontweight="bold", color="#333333",
                arrowprops=dict(arrowstyle="-", color="#8c8c8c", linewidth=1.1),
            )

    ax.set_title(f"{title}\n(n = {total} compounds)",
                 fontsize=fs + 2, fontweight="bold", pad=14)
    # 固定画布范围（而非 bbox_inches="tight"），否则外侧引线标签多的那张图
    # 会被裁成不同宽度，两张饼图并排时大小对不上
    ax.axis("off")

    out_stem.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", facecolor="white")
    plt.close(fig)
    print(f"  已输出 {out_stem}.png / .pdf")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", default="stage_code",
                    help="饼图按化合物表中的哪一列统计（默认 stage_code）")
    args = ap.parse_args()

    print("[1/4] 读取 benchmark 表")
    bench = {k: read_benchmark(p) for k, p in BENCH.items()}

    print("[2/4] 读取化合物表")
    ref = read_compounds()
    if args.field not in ref.columns:
        sys.exit(f"[ERROR] 化合物表中没有 '{args.field}' 列")
    ref_keys = set(ref["norm_key"])

    print("[3/4] 绘制饼图")
    for kind, tbl in bench.items():
        unmatched = tbl.loc[~tbl["norm_key"].isin(ref_keys), "compound_in_bench"].tolist()
        if unmatched:
            print(f"  [WARN] {LABEL[kind]}: {len(unmatched)} 个化合物不在化合物表中，"
                  f"未计入饼图 → {unmatched}")

        sub = tbl.merge(ref[["norm_key", args.field]], on="norm_key", how="inner")
        plot_pie(sub[args.field].value_counts(),
                 f"Development stage of hit compounds\n{LABEL[kind]}",
                 BENCH[kind].parent / "dev_stage_pie")

    print("[4/4] 输出带命中标记的化合物表")
    out = ref.copy()
    out["targeted hit in cells"] = out["norm_key"].isin(
        set(bench["cells"]["norm_key"])).map({True: "Yes", False: "No"})
    out["targeted hit in lysates"] = out["norm_key"].isin(
        set(bench["lysates"]["norm_key"])).map({True: "Yes", False: "No"})
    out = out.drop(columns=["norm_key"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / "elife-95595-supp1-v1_annotated"
    out.to_excel(f"{stem}.xlsx", index=False)
    out.to_csv(f"{stem}.csv", index=False, encoding="utf-8-sig")   # BOM: Excel 不乱码
    print(f"  已输出 {stem}.xlsx / .csv   ({len(out)} 行, {len(out.columns)} 列)")

    # 一致性自检: Assayed = No 的化合物理论上不可能出现在对应 benchmark 表中，
    # 若 (No, Yes) 那格非零，说明 benchmark 表混入了另一数据源的化合物
    for assay, hitcol in (("Assayed in cells", "targeted hit in cells"),
                          ("Assayed in lysates", "targeted hit in lysates")):
        if assay in out.columns:
            ct = pd.crosstab(out[assay], out[hitcol])
            print(f"\n  {assay} × {hitcol}")
            print("  " + ct.to_string().replace("\n", "\n  "))
            bad = ct.loc["No", "Yes"] if ("No" in ct.index and "Yes" in ct.columns) else 0
            if bad:
                print(f"  [WARN] 有 {bad} 个化合物标记为未检测却出现在 benchmark 表中，请核查上游过滤")


if __name__ == "__main__":
    main()
