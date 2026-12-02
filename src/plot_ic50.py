# -*- coding: utf-8 -*-
"""
读取 Cytation5 导出的 IC50 排版表，绘制单个化合物的量效曲线（Prism 风格）。

表格约定（本文件 260206-HepG2-IC50_LWQ.xlsx）：
    第 1 行放化合物名（如 C136 / C132），其左侧两列分别是 "M"（摩尔浓度）和 "μM"
    化合物名所在列起 3 列为复孔 OD 值，第 4 列为均值
    浓度为 0 的那一行是 DMSO 对照，用于归一化到 100%

用法：
    python plot_ic50.py                      # 默认画 C132
    python plot_ic50.py --compound C136      # 画别的化合物
    python plot_ic50.py --bottom 0           # 把下平台固定为 0
"""

import argparse
import re

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ---------------------------------------------------------------- 全局样式
plt.rcParams.update({
    "font.family": "sans-serif",
    # Arial 优先；容器/Linux 上自动回退到度量兼容的 Liberation Sans
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "axes.linewidth": 1.5,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1.5,
    "ytick.major.width": 1.5,
    "xtick.major.size": 5,
    "ytick.major.size": 5,
    "pdf.fonttype": 42,   # 矢量字体可编辑，方便投稿
    "ps.fonttype": 42,
})


# ------------------------------------------------------------ 1. 读取数据
def read_compound_block(xlsx_path, compound, sheet=0, n_replicates=3):
    """在表头行里定位化合物名，向左找摩尔浓度列，向右取复孔 OD。"""
    raw = pd.read_excel(xlsx_path, sheet_name=sheet, header=None)

    hit = np.argwhere(raw.astype(str).values == compound)
    if len(hit) == 0:
        raise ValueError(f"表里没找到化合物 {compound}")
    r0, c_name = hit[0]

    # 化合物名左边第 2 列 = 摩尔浓度 M，左边第 1 列 = μM
    c_molar, c_um = c_name - 2, c_name - 1
    od_cols = list(range(c_name, c_name + n_replicates))

    # 从表头下一行开始，直到浓度列出现空值
    rows = []
    r = r0 + 1
    while r < len(raw) and pd.notna(raw.iat[r, c_molar]):
        conc = float(raw.iat[r, c_molar])
        ods = [float(raw.iat[r, c]) for c in od_cols]
        label = raw.iat[r, c_um]
        rows.append({"conc_M": conc, "label": label, "od": ods})
        r += 1

    df = pd.DataFrame(rows)
    df["od_mean"] = df["od"].apply(np.mean)
    df["od_sd"] = df["od"].apply(lambda v: np.std(v, ddof=1))
    return df


def normalize(df):
    """以浓度为 0 的 DMSO 孔为 100% 活力。"""
    ctrl = df.loc[df["conc_M"] == 0, "od"]
    if ctrl.empty:
        raise ValueError("没有找到浓度为 0 的 DMSO 对照行")
    ctrl_mean = np.mean(np.concatenate(ctrl.values))

    dose = df[df["conc_M"] > 0].copy()
    dose["viab_rep"] = dose["od"].apply(lambda v: np.array(v) / ctrl_mean * 100)
    dose["viab_mean"] = dose["viab_rep"].apply(np.mean)
    dose["viab_sd"] = dose["viab_rep"].apply(lambda v: np.std(v, ddof=1))
    dose["logM"] = np.log10(dose["conc_M"])
    return dose.sort_values("logM").reset_index(drop=True), ctrl_mean


# ------------------------------------------------------------ 2. 四参数拟合
def four_pl(x, top, bottom, logIC50, hill):
    """x 为 log10(浓度 M)。参数含义与 Prism 的
    log(inhibitor) vs. response -- Variable slope 一致：
    Top = 低浓度平台，Bottom = 高浓度平台，hill > 0 表示下降型曲线。"""
    return bottom + (top - bottom) / (1 + 10 ** ((x - logIC50) * hill))


def fit_curve(logM, y, fix_bottom=None, fix_top=None):
    p0 = [max(y), min(y), np.median(logM), 1.0]
    lo = [-np.inf, -np.inf, logM.min() - 2, 0.1]
    hi = [np.inf, np.inf, logM.max() + 2, 20]

    # 固定平台：用极窄边界代替，写法比拆函数简单且不影响其余参数
    if fix_top is not None:
        p0[0], lo[0], hi[0] = fix_top, fix_top - 1e-9, fix_top + 1e-9
    if fix_bottom is not None:
        p0[1], lo[1], hi[1] = fix_bottom, fix_bottom - 1e-9, fix_bottom + 1e-9

    popt, pcov = curve_fit(four_pl, logM, y, p0=p0, bounds=(lo, hi), maxfev=50000)

    resid = y - four_pl(logM, *popt)
    ss_res = np.sum(resid ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot
    return popt, np.sqrt(np.diag(pcov)), r2


# ------------------------------------------------------------ 3. 绘图
def plot(dose, popt, compound, title, out_prefix,
         xlim=(-12, -4), ylim=(-10, 150), yticks=(0, 50, 100, 150),
         show_replicates=False, show_error=False, color="blue"):
    fig, ax = plt.subplots(figsize=(4.2, 3.4), dpi=300)

    xs = np.linspace(dose["logM"].min() - 0.5, dose["logM"].max() + 0.5, 400)
    ax.plot(xs, four_pl(xs, *popt), "-", color=color, lw=1.5, zorder=1)

    if show_replicates:
        for _, row in dose.iterrows():
            ax.plot([row["logM"]] * len(row["viab_rep"]), row["viab_rep"],
                    "o", color=color, ms=5, mec=color, zorder=3)
    else:
        if show_error:
            ax.errorbar(dose["logM"], dose["viab_mean"], yerr=dose["viab_sd"],
                        fmt="o", color=color, ms=6, capsize=3, elinewidth=1.2, zorder=3)
        else:
            ax.plot(dose["logM"], dose["viab_mean"], "o", color=color, ms=6, zorder=3)

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(np.arange(xlim[0], xlim[1] + 1, 2))
    ax.set_yticks(yticks)
    ax.set_xlabel("Compound, log M", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cell viability%", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=8)
    ax.tick_params(labelsize=10)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_prefix}.{ext}", bbox_inches="tight",
                    transparent=False, facecolor="white")
    plt.close(fig)


# ------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default="/mnt/user-data/uploads/260206-HepG2-IC50_LWQ.xlsx")
    ap.add_argument("--compound", default="C132")
    ap.add_argument("--title", default=None, help="图标题，默认 260206-HepG2-<化合物>")
    ap.add_argument("--out", default=None)
    ap.add_argument("--bottom", type=float, default=None, help="固定下平台，例如 0")
    ap.add_argument("--top", type=float, default=None, help="固定上平台，例如 100")
    ap.add_argument("--replicates", action="store_true", help="画出每个复孔而不是均值")
    ap.add_argument("--error", action="store_true", help="均值点上加 SD 误差棒")
    args = ap.parse_args()

    df = read_compound_block(args.xlsx, args.compound)
    dose, ctrl = normalize(df)

    popt, perr, r2 = fit_curve(dose["logM"].values, dose["viab_mean"].values,
                               fix_bottom=args.bottom, fix_top=args.top)
    top, bottom, logIC50, hill = popt
    ic50_uM = 10 ** logIC50 * 1e6

    print(f"化合物: {args.compound}   DMSO 对照 OD 均值 = {ctrl:.3f}")
    print(dose[["conc_M", "label", "viab_mean", "viab_sd"]].to_string(index=False))
    print(f"\n四参数拟合: Top={top:.2f}%  Bottom={bottom:.2f}%  "
          f"HillSlope={hill:.2f}  R²={r2:.4f}")
    print(f"logIC50 = {logIC50:.3f} ± {perr[2]:.3f}   →   IC50 = {ic50_uM:.3f} μM")

    stem = re.sub(r"\W+", "_", f"260206_HepG2_{args.compound}")
    out = args.out or f"/mnt/user-data/outputs/{stem}"
    title = args.title or f"260206-HepG2-{args.compound}"
    plot(dose, popt, args.compound, title, out,
         show_replicates=args.replicates, show_error=args.error)

    dose_out = dose[["conc_M", "label", "viab_mean", "viab_sd"]].copy()
    dose_out.columns = ["conc_M", "conc_uM", "viability_mean_%", "viability_SD_%"]
    dose_out.to_csv(f"{out}_normalized.csv", index=False)
    print(f"\n已输出: {out}.png / {out}.pdf / {out}_normalized.csv")


if __name__ == "__main__":
    main()
