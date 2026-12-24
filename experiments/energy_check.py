"""能量守恆檢查，產生 figures/energy_conservation.png。

左圖：動能與位能互相轉換，但總能量維持不變。
右圖：時間步長 dt 減半時，總能量誤差縮小多少。Velocity Verlet 是二階方法，
      誤差應該與 dt^2 成正比；同時比較撞牆時有沒有做碰撞時刻修正。
"""

import sys
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # 讓這支腳本不管從哪裡執行都找得到 md 套件

import matplotlib.pyplot as plt
import numpy as np

from md.config import Config
from md.simulation import simulate
from md.visualize import COLORS, style_axes

DTS = np.array([0.008, 0.004, 0.002, 0.001])
SEEDS = range(30)  # 誤差大小受偶發的近距離碰撞影響，要多跑幾次取平均


def energy_history(cfg, duration, correct_walls=True):
    """跑一段時間，回傳 (時間, 動能, 位能, 總能量)，能量是每顆粒子的平均值。"""
    steps = round(duration / cfg.dt)
    states = islice(simulate(cfg, correct_walls=correct_walls), steps + 1)
    data = np.array([[s.time, s.kinetic, s.potential, s.total] for s in states]).T
    data[1:] /= cfg.n
    return data


def rms_error(dt, correct_walls):
    """總能量偏離初始值的方均根，對不同亂數種子取平均。"""
    errors = []
    for seed in SEEDS:
        cfg = Config(n=64, dt=dt, seed=seed)
        total = energy_history(cfg, duration=5.0, correct_walls=correct_walls)[3]
        errors.append(np.sqrt(np.mean((total - total[0]) ** 2)))
    return np.mean(errors)


def plot_energy(ax):
    cfg = Config(density=0.3)
    time, kinetic, potential, total = energy_history(cfg, duration=20.0)
    drift = np.abs(total - total[0]).max()
    for name, values in zip(COLORS, (kinetic, potential, total)):
        ax.plot(time, values, color=COLORS[name], linewidth=2)
        ax.annotate(name, (time[-1], values[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center")
    ax.set(xlabel="time", ylabel="energy per particle", xlim=(0, time[-1]),
           title=f"Total energy stays constant (max deviation {drift:.1e})")
    print(f"總能量最大偏差：每顆粒子 {drift:.1e}")


def plot_convergence(ax):
    cases = [("simple reflection", False, "#f47230", "s"),
             ("with collision-time correction", True, "#257de0", "o")]
    for label, correct, color, marker in cases:
        errors = np.array([rms_error(dt, correct) for dt in DTS])
        slope = np.polyfit(np.log(DTS), np.log(errors), 1)[0]
        ax.loglog(DTS, errors, marker=marker, markersize=8, linewidth=2, color=color,
                  label=f"{label}: error ~ dt^{slope:.1f}")
        print(f"{label}: 斜率 {slope:.2f}，誤差 {errors}")
    # 參考線：斜率剛好是 2，方便用眼睛比較
    ax.loglog(DTS, errors[1] * (DTS / DTS[1]) ** 2, "--", color="#9c9c9c", linewidth=1.5,
              zorder=1, label="reference: dt^2")
    ax.set_xticks(DTS, [f"{dt:g}" for dt in DTS])
    ax.minorticks_off()
    ax.set(xlabel="time step dt", ylabel="RMS energy error per particle",
           title="Correcting wall collisions makes the error shrink faster")
    ax.legend(frameon=False, loc="upper left")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for ax in axes:
        style_axes(ax)
    print("模擬中，大約需要一分鐘……")
    plot_energy(axes[0])
    plot_convergence(axes[1])
    output = ROOT / "figures" / "energy_conservation.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"已存檔：{output}")


if __name__ == "__main__":
    main()
