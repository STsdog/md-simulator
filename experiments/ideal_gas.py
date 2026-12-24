"""理想氣體定律在什麼時候失效，產生 figures/ideal_gas.png。

固定溫度，改變密度，量 PA / NkT。理想氣體的值永遠是 1，
偏離 1 的程度就是粒子大小與吸引力造成的影響。
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # 讓這支腳本不管從哪裡執行都找得到 md 套件

import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from md.config import Config
from md.forces import lj_potential, pair_virial
from md.measure import virial_pressure, wall_pressure
from md.simulation import simulate
from md.visualize import style_axes

TEMPERATURES = [0.8, 1.4, 4.0]
DENSITIES = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6]
N = 256
DT = 0.004
EQUILIBRATION = 20.0  # 先跑這麼久讓系統達到平衡，不列入計算
PRODUCTION = 160.0    # 接著量測這麼久
EVERY = 20            # 每 20 步記錄一次
BLOCKS = 10           # 把量測時間切成 10 段，由各段的差異估計誤差
TOLERANCE = 0.05      # 偏離超過 5% 就視為理想氣體定律失效
STYLES = {0.8: ("#257de0", "o"), 1.4: ("#00b894", "s"), 4.0: ("#f47230", "^")}


def measure(point):
    """量一個 (溫度, 密度) 的 PA / NkT，回傳 (撞牆法, 撞牆法的誤差, 維里法)。"""
    t, density = point
    cfg = Config(n=N, density=density, temperature=t, dt=DT)
    states = simulate(cfg, every=EVERY, hold_temperature=True)
    skip = round(EQUILIBRATION / (DT * EVERY))
    count = round(PRODUCTION / (DT * EVERY))
    ideal = density * t  # 理想氣體的壓力 NkT / A

    impulses, virial = [], []
    for s in islice(states, skip, skip + count + 1):
        impulses.append(s.wall_impulse)
        virial.append(virial_pressure(s.kinetic, pair_virial(s.positions, cfg.cutoff), cfg.box))

    per_block = np.diff(impulses[:: count // BLOCKS])
    wall = wall_pressure(per_block, PRODUCTION / BLOCKS, cfg.box) / ideal
    return wall.mean(), wall.std(ddof=1) / np.sqrt(BLOCKS), np.mean(virial) / ideal


def second_virial(t, cutoff=Config.cutoff):
    """第二維里係數 B2(T) = -pi * 積分 (exp(-V/T) - 1) r dr。

    只考慮兩顆粒子互相作用時，低密度的理論值是 PA / NkT = 1 + B2 * 密度。
    """
    shift = lj_potential(cutoff**2)

    def integrand(r):
        return (np.exp(-(lj_potential(r**2) - shift) / t) - 1.0) * r

    # 從 0.01 開始積分：r 更小時位能已經大到 exp(-V/T) = 0
    core = -0.5 * 0.01**2
    return -np.pi * (core + quad(integrand, 0.01, cutoff, points=[0.9, 1.12], limit=200)[0])


def first_failure(density, z):
    """|z - 1| 第一次超過 TOLERANCE 的密度（在相鄰兩點之間線性內插）。"""
    deviation = np.abs(np.insert(z, 0, 1.0) - 1.0)  # 密度趨近 0 時一定是理想氣體
    density = np.insert(density, 0, 0.0)
    k = np.argmax(deviation > TOLERANCE)
    if deviation[k] <= TOLERANCE:
        return None
    fraction = (TOLERANCE - deviation[k - 1]) / (deviation[k] - deviation[k - 1])
    return density[k - 1] + fraction * (density[k] - density[k - 1])


def main():
    points = list(product(TEMPERATURES, DENSITIES))
    print(f"共 {len(points)} 個 (溫度, 密度)，模擬中，大約需要幾分鐘……")
    with ProcessPoolExecutor() as pool:  # 每個點互不相關，分給多個 CPU 核心同時跑
        results = np.array(list(pool.map(measure, points)))
    results = results.reshape(len(TEMPERATURES), len(DENSITIES), 3)
    density = np.array(DENSITIES)

    fig, ax = plt.subplots(figsize=(8.5, 5.6), layout="constrained")
    style_axes(ax)
    ax.axhspan(1 - TOLERANCE, 1 + TOLERANCE, color="#efefef", zorder=0)
    ax.axhline(1.0, color="#191919", linewidth=1.5)
    ax.annotate("ideal gas (shaded: within 5%)", (0.3, 1.0), xytext=(0, -4),
                textcoords="offset points", ha="center", va="top")

    for t, (wall, error, virial) in zip(TEMPERATURES, results.transpose(0, 2, 1)):
        color, marker = STYLES[t]
        b2 = second_virial(t)
        ax.plot(density, virial, color=color, linewidth=2, label=f"T = {t}")
        ax.errorbar(density, wall, yerr=error, color=color, marker=marker, markersize=8,
                    linestyle="none", capsize=3)
        low = np.array([0.0, 0.15])
        ax.plot(low, 1.0 + b2 * low, color=color, linewidth=1.5, linestyle=":")

        limit = first_failure(density, virial)
        text = "量測範圍內都沒有" if limit is None else f"密度 {limit:.3f}"
        print(f"\nT = {t}：B2 = {b2:+.3f}，偏離理想氣體 {TOLERANCE:.0%} 的位置：{text}")
        print("  密度   撞牆法           維里法   1 + B2 * 密度")
        for d, w, e, v in zip(density, wall, error, virial):
            print(f"  {d:.2f}   {w:.3f} +- {e:.3f}   {v:.3f}    {1 + b2 * d:.3f}")

    print(f"\n理論的波以耳溫度（B2 = 0）：T = {brentq(second_virial, 1.0, 3.0):.3f}")
    ax.set(xlabel="density N/A", ylabel="PA / NkT", xlim=(0, 0.62),
           title="Where the ideal gas law breaks down")
    ax.plot([], [], color="#666666", marker="o", markersize=8, linestyle="none",
            label="pressure from wall collisions")
    ax.plot([], [], color="#666666", linewidth=2, label="pressure from the virial theorem")
    ax.plot([], [], color="#666666", linewidth=1.5, linestyle=":",
            label="low-density theory: 1 + B2 x density")
    ax.legend(frameon=False, loc="upper left")
    output = ROOT / "figures" / "ideal_gas.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"已存檔：{output}")


if __name__ == "__main__":
    main()
