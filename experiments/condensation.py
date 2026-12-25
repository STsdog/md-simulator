"""降溫時氣體怎麼凝結，產生 figures/condensation.png。

每個溫度都從均勻分布的氣體開始，維持在該溫度一段時間，
再看有多少比例的粒子聚成團塊，並與臨界溫度比較。
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # 讓這支腳本不管從哪裡執行都找得到 md 套件

import matplotlib.pyplot as plt
import numpy as np

from md.config import Config
from md.measure import is_condensed
from md.simulation import simulate
from md.visualize import draw_particles, style_axes

TEMPERATURES = [1.0, 0.8, 0.6, 0.55, 0.5, 0.475, 0.45, 0.425, 0.4, 0.35]
SNAPSHOTS = [1.0, 0.6, 0.5, 0.45, 0.4, 0.35]  # 要畫出粒子位置的溫度
SEEDS = range(3)
N = 1000
DENSITY = 0.2
DT = 0.005
HOLD = 300.0      # 先維持這麼久，讓團塊有時間形成
MEASURE = 50.0    # 接著量測這麼久
EVERY = 100       # 每 100 步記錄一次
GAS, CONDENSED = "#f47230", "#257de0"

CRITICAL_LITERATURE = 0.459  # Smit & Frenkel (1991)，相同的截斷平移位能
CRITICAL_VAN_DER_WAALS = 0.50  # 由 van_der_waals.py 的 a、b 推算


def measure(point):
    """跑一次模擬，回傳 (凝結粒子的平均比例, 最後的粒子位置)。"""
    t, seed = point
    cfg = Config(n=N, density=DENSITY, temperature=t, dt=DT, seed=seed)
    skip = round(HOLD / (DT * EVERY))
    count = round(MEASURE / (DT * EVERY))
    states = islice(simulate(cfg, every=EVERY, hold_temperature=True), skip, skip + count + 1)
    fractions = []
    for state in states:
        fractions.append(is_condensed(state.positions).mean())
    return np.mean(fractions), state.positions


def main():
    points = list(product(TEMPERATURES, SEEDS))
    print(f"共 {len(points)} 次模擬，每次 {N} 顆粒子，大約需要幾分鐘……")
    with ProcessPoolExecutor() as pool:  # 每次模擬互不相關，分給多個 CPU 核心同時跑
        results = dict(zip(points, pool.map(measure, points)))

    fractions = np.array([[results[t, s][0] for s in SEEDS] for t in TEMPERATURES])
    mean = fractions.mean(axis=1)
    error = fractions.std(axis=1, ddof=1) / np.sqrt(len(SEEDS))

    fig = plt.figure(figsize=(15.5, 6.2), layout="constrained")
    left, right = fig.subfigures(1, 2, width_ratios=[1.55, 1])

    box = Config(n=N, density=DENSITY).box
    for ax, t in zip(left.subplots(2, 3).flat, SNAPSHOTS):
        positions = results[t, 0][1]
        colors = np.where(is_condensed(positions), CONDENSED, GAS)
        draw_particles(ax, positions, box, facecolors=colors)
        ax.set(xticks=[], yticks=[], title=f"T = {t}")

    ax = right.subplots()
    style_axes(ax)
    ax.errorbar(TEMPERATURES, mean, yerr=error, color=CONDENSED, marker="o", markersize=8,
                linewidth=2, capsize=3)
    for value, name, style in [(CRITICAL_LITERATURE, "critical T, literature", "-"),
                               (CRITICAL_VAN_DER_WAALS, "critical T, our van der Waals fit", "--")]:
        ax.axvline(value, color="#666666", linewidth=1.5, linestyle=style,
                   label=f"{name}: {value:.2f}")
    ax.set(xlabel="temperature", ylabel="fraction of condensed particles (blue)", ylim=(0, 1),
           title="Cooling makes the gas condense")
    ax.legend(frameon=False, loc="upper right")

    print("  溫度    凝結比例")
    for t, m, e in zip(TEMPERATURES, mean, error):
        print(f"  {t:.3f}   {m:.3f} +- {e:.3f}")
    print(f"一半粒子凝結的溫度：{np.interp(0.5, mean, TEMPERATURES):.3f}")

    output = ROOT / "figures" / "condensation.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=130)
    print(f"已存檔：{output}")


if __name__ == "__main__":
    main()
