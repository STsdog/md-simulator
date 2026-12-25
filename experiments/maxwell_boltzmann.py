"""速率分布與 Maxwell-Boltzmann 理論的比較，產生 figures/maxwell_boltzmann.png。

一開始所有粒子的速率幾乎相同。模擬過程不控制溫度，也沒有用到任何分布公式，
所以最後出現的分布完全是碰撞造成的。
"""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # 讓這支腳本不管從哪裡執行都找得到 md 套件

import matplotlib.pyplot as plt
import numpy as np

from md.config import Config
from md.measure import maxwell_boltzmann
from md.simulation import simulate
from md.visualize import style_axes

SEEDS = range(12)     # 用不同的初始方向各跑一次，增加統計量
DURATION = 20.0
EQUILIBRIUM = 10.0    # 這個時間之後當作已經達到平衡
EVERY = 50            # 每 50 步（0.1 個時間單位）記錄一次
BLUE, ORANGE = "#257de0", "#f47230"


def record_speeds(seed):
    """跑一次模擬，回傳形狀 (時刻數, N) 的速率陣列。"""
    cfg = Config(seed=seed)
    frames = round(DURATION / (cfg.dt * EVERY)) + 1
    states = islice(simulate(cfg, every=EVERY), frames)
    return np.array([np.linalg.norm(s.velocities, axis=1) for s in states])


def plot_histogram(ax, speeds, title):
    """畫速率的直方圖，疊上相同溫度的理論曲線。"""
    t = np.mean(speeds**2) / 2.0  # T = <v^2> / 2
    ax.hist(speeds.ravel(), bins=np.linspace(0, 5.5, 45), density=True,
            color=BLUE, edgecolor="white", linewidth=0.8, label="simulation")
    v = np.linspace(0, 5.5, 300)
    ax.plot(v, maxwell_boltzmann(v, t), color=ORANGE, linewidth=2.5,
            label="Maxwell-Boltzmann theory")
    ax.set(xlabel="speed", ylabel="probability density", xlim=(0, 5.5),
           title=f"{title} (T = {t:.2f})")
    ax.legend(frameon=False)
    return t


def main():
    print("模擬中，大約需要一分鐘……")
    with ProcessPoolExecutor() as pool:  # 每個種子互不相關，分給多個 CPU 核心同時跑
        speeds = np.stack(list(pool.map(record_speeds, SEEDS)), axis=1)
    time = np.linspace(0.0, DURATION, len(speeds))  # speeds 的形狀是 (時刻, 種子, 粒子)
    settled = speeds[time >= EQUILIBRIUM]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), layout="constrained")
    for ax in axes:
        style_axes(ax)

    plot_histogram(axes[0], speeds[0], "Start: all speeds nearly equal")
    t = plot_histogram(axes[1], settled, "After collisions")

    # <v^4> / <v^2>^2：所有速率相同時是 1，Maxwell-Boltzmann 分布時剛好是 2
    ratio = np.mean(speeds**4, axis=(1, 2)) / np.mean(speeds**2, axis=(1, 2)) ** 2
    axes[2].plot(time, ratio, color=BLUE, linewidth=2)
    axes[2].axhline(2.0, color=ORANGE, linewidth=2, linestyle="--")
    axes[2].annotate("Maxwell-Boltzmann theory: 2", (0, 2.0), xytext=(6, 8),
                     textcoords="offset points")
    axes[2].set(xlabel="time", ylabel="<v^4> / <v^2>^2", xlim=(0, DURATION), ylim=(0.95, 2.2),
                title="Approach to equilibrium")

    print(f"平衡後的溫度 T = {t:.3f}")
    print(f"平均速率：模擬 {settled.mean():.4f}，理論 sqrt(pi T / 2) = {np.sqrt(np.pi * t / 2):.4f}")
    final_ratio = ratio[time >= EQUILIBRIUM].mean()
    print(f"<v^4>/<v^2>^2：一開始 {ratio[0]:.3f}，平衡後 {final_ratio:.3f}，理論 2")

    output = ROOT / "figures" / "maxwell_boltzmann.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"已存檔：{output}")


if __name__ == "__main__":
    main()
