"""用模擬數據擬合凡得瓦方程式，產生 figures/van_der_waals.png。

二維的凡得瓦方程式：(P + a rho^2)(1 - b rho) = rho T，也就是

    PA / NkT = 1 / (1 - b rho) - a rho / T

a 代表吸引力，b 代表每顆粒子占掉的面積。用三個溫度的數據求出 a、b，
再拿去預測另一個沒有參與擬合的溫度，檢查它是不是真的有預測能力。
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import islice, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # 讓這支腳本不管從哪裡執行都找得到 md 套件

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit

from md.config import Config
from md.forces import pair_virial
from md.measure import virial_pressure
from md.simulation import simulate
from md.visualize import style_axes

FIT_TEMPERATURES = [0.8, 1.4, 4.0]
TEST_TEMPERATURE = 2.0   # 只用來檢查預測，不參與擬合
DENSITIES = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5])
FIT_MAX_DENSITY = 0.4    # 密度更高時凡得瓦方程式本身就不準，不拿來擬合
N = 1024                 # 粒子多，牆壁的影響才小；有 cell list 才跑得動
DT = 0.004
EQUILIBRATION = 20.0     # 先跑這麼久讓系統達到平衡，不列入計算
PRODUCTION = 40.0        # 接著量測這麼久
EVERY = 20               # 每 20 步記錄一次
STYLES = {0.8: ("#257de0", "o"), 1.4: ("#00b894", "s"), 4.0: ("#f47230", "^"),
          TEST_TEMPERATURE: ("#191919", "D")}


def measure(point):
    """量一個 (溫度, 密度) 的 PA / NkT。"""
    t, density = point
    cfg = Config(n=N, density=density, temperature=t, dt=DT)
    states = simulate(cfg, every=EVERY, hold_temperature=True)
    skip = round(EQUILIBRATION / (DT * EVERY))
    count = round(PRODUCTION / (DT * EVERY))
    pressures = [virial_pressure(s.kinetic, pair_virial(s.positions, cfg.cutoff), cfg.box)
                 for s in islice(states, skip, skip + count)]
    return np.mean(pressures) / (density * t)


def van_der_waals(point, a, b):
    """凡得瓦方程式的 PA / NkT，point = (溫度, 密度)。"""
    t, density = point
    return 1.0 / (1.0 - b * density) - a * density / t


def plot_isotherms(ax, results, a, b):
    curve = np.linspace(0.0, DENSITIES.max(), 200)
    for t, z in results.items():
        color, marker = STYLES[t]
        test = t == TEST_TEMPERATURE
        ax.plot(DENSITIES, z, color=color, marker=marker, markersize=8, linestyle="none",
                markerfacecolor="white" if test else color, markeredgewidth=1.5,
                label=f"T = {t}" + (" (not used in the fit)" if test else ""))
        inside = curve <= FIT_MAX_DENSITY
        ax.plot(curve[inside], van_der_waals((t, curve[inside]), a, b), color=color, linewidth=2)
        ax.plot(curve[~inside], van_der_waals((t, curve[~inside]), a, b), color=color,
                linewidth=1.5, linestyle=":")
    ax.axhline(1.0, color="#9c9c9c", linewidth=1.5)
    ax.annotate("ideal gas", (0.3, 1.0), xytext=(0, -5),
                textcoords="offset points", ha="center", va="top")
    ax.set(xlabel="density N/A", ylabel="PA / NkT", xlim=(0, 0.52),
           title=f"Points: simulation. Lines: van der Waals, a = {a:.2f}, b = {b:.2f}")
    ax.legend(frameon=False, loc="upper left")


def plot_errors(ax, results, a, b):
    z = np.array(list(results.values()))
    vdw = np.array([van_der_waals((t, DENSITIES), a, b) for t in results])
    for name, model, color, marker in [("ideal gas", 1.0, "#f47230", "s"),
                                       ("van der Waals", vdw, "#257de0", "o")]:
        error = 100.0 * np.mean(np.abs(model / z - 1.0), axis=0)
        ax.plot(DENSITIES, error, color=color, marker=marker, markersize=8, linewidth=2,
                label=name)
        print(f"{name} 的平均誤差（密度 {FIT_MAX_DENSITY} 以下）："
              f"{error[DENSITIES <= FIT_MAX_DENSITY].mean():.1f}%")
    ax.axvspan(FIT_MAX_DENSITY, 0.52, color="#efefef", zorder=0)
    ax.annotate("outside\nfit range", (0.46, 0.6), xycoords=("data", "axes fraction"),
                ha="center", va="top")
    ax.set(xlabel="density N/A", ylabel="average error in pressure (%)", xlim=(0, 0.52),
           title="How far each equation is from the simulation")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left")


def main():
    temperatures = FIT_TEMPERATURES + [TEST_TEMPERATURE]
    points = list(product(temperatures, DENSITIES))
    print(f"共 {len(points)} 個 (溫度, 密度)，每個 {N} 顆粒子，大約需要幾分鐘……")
    with ProcessPoolExecutor() as pool:
        z = np.array(list(pool.map(measure, points))).reshape(len(temperatures), -1)
    results = dict(zip(temperatures, z))

    used = DENSITIES <= FIT_MAX_DENSITY
    t_fit = np.repeat(FIT_TEMPERATURES, used.sum())
    density_fit = np.tile(DENSITIES[used], len(FIT_TEMPERATURES))
    z_fit = np.concatenate([results[t][used] for t in FIT_TEMPERATURES])
    (a, b), _ = curve_fit(van_der_waals, (t_fit, density_fit), z_fit, p0=(1.0, 1.0))
    print(f"擬合結果：a = {a:.3f}，b = {b:.3f}")

    z_test = results[TEST_TEMPERATURE][used]
    predicted = van_der_waals((TEST_TEMPERATURE, DENSITIES[used]), a, b)
    print(f"預測沒看過的 T = {TEST_TEMPERATURE}："
          f"最大誤差 {100 * np.abs(predicted / z_test - 1).max():.1f}%，"
          f"理想氣體則是 {100 * np.abs(1 / z_test - 1).max():.1f}%")
    print(f"由 a、b 推算的臨界點：T_c = 8a / 27b = {8 * a / (27 * b):.3f}，"
          f"密度 = 1 / 3b = {1 / (3 * b):.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    for ax in axes:
        style_axes(ax)
    plot_isotherms(axes[0], results, a, b)
    plot_errors(axes[1], results, a, b)
    output = ROOT / "figures" / "van_der_waals.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"已存檔：{output}")


if __name__ == "__main__":
    main()
