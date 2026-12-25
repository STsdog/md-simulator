"""動畫與畫圖。圖上的文字用英文，避免不同電腦缺中文字型時變成方框。"""

from itertools import chain

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import EllipseCollection
from matplotlib.colors import LinearSegmentedColormap

from md.config import Config
from md.measure import temperature
from md.simulation import simulate

COLORS = {"kinetic": "#f47230", "potential": "#257de0", "total": "#191919"}
SPEED_CMAP = LinearSegmentedColormap.from_list("speed", ["#cce3fd", "#338ced", "#0e3d7e"])


def style_axes(ax):
    """拿掉多餘的框線，格線調淡，讓資料比較明顯。"""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


def draw_particles(ax, positions, box, **style) -> EllipseCollection:
    """在盒子裡畫出所有粒子，回傳圖形物件。

    圓的直徑設成 1 個 sigma，所以畫面上看到的大小就是粒子真正的大小。
    """
    particles = EllipseCollection(
        widths=1.0, heights=1.0, angles=0.0, units="xy",
        offsets=positions, offset_transform=ax.transData, **style,
    )
    ax.add_collection(particles)
    ax.set(xlim=(0, box), ylim=(0, box), aspect="equal")
    return particles


def animate(cfg: Config, steps_per_frame: int = 20, frames: int | None = None, save=None,
            hold_temperature: bool = False, schedule=None):
    """左邊畫粒子（顏色代表速率），右邊即時畫能量。

    save 是 None 就開視窗播放，直到使用者關掉；給檔名就存成 GIF。
    回傳播放過的所有狀態（Snapshot 的 list）。
    """
    states = simulate(cfg, every=steps_per_frame, hold_temperature=hold_temperature,
                      schedule=schedule)
    first = next(states)

    fig, (ax_box, ax_energy) = plt.subplots(1, 2, figsize=(10.5, 5), layout="constrained")

    particles = draw_particles(ax_box, first.positions, cfg.box,
                               cmap=SPEED_CMAP, edgecolors="#0e3d7e", linewidths=0.4)
    particles.set_array(np.linalg.norm(first.velocities, axis=1))
    particles.set_clim(0.0, 3.0 * np.sqrt(cfg.temperature))
    ax_box.set(xlabel="x", ylabel="y")
    fig.colorbar(particles, ax=ax_box, label="speed", shrink=0.8)
    title = ax_box.set_title("")

    style_axes(ax_energy)
    ax_energy.set(xlabel="time", ylabel="energy per particle", title="Energy")
    lines = {
        name: ax_energy.plot([], [], color=color, linewidth=2, label=name)[0]
        for name, color in COLORS.items()
    }
    ax_energy.legend(loc="center right", frameon=False)

    history = []  # 播放過的狀態
    curves = []   # 每格的 (時間, 動能, 位能, 總能量)，能量是每顆粒子的平均值

    def update(state):
        history.append(state)
        curves.append([state.time, state.kinetic / cfg.n, state.potential / cfg.n,
                       state.total / cfg.n])
        particles.set_offsets(state.positions)
        particles.set_array(np.linalg.norm(state.velocities, axis=1))
        title.set_text(f"t = {state.time:6.2f}    T = {temperature(state.velocities):.3f}")

        data = np.array(curves)
        for column, line in enumerate(lines.values(), start=1):
            line.set_data(data[:, 0], data[:, column])
        ax_energy.set_xlim(0.0, max(data[-1, 0], 1.0))
        low, high = data[:, 1:].min(), data[:, 1:].max()
        margin = 0.1 * (high - low) + 0.05
        ax_energy.set_ylim(low - margin, high + margin)

    def until_diverged():
        """從 t = 0 開始逐格給出狀態；數值發散就印出原因並停止動畫。"""
        try:
            yield from chain([first], states)
        except FloatingPointError as error:
            print(f"錯誤：{error}")

    # 版面只排一次。每格都重排的話，動畫會慢好幾倍
    update(first)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    history.clear()
    curves.clear()

    # init_func 不做事，否則 matplotlib 會先偷跑第一格
    animation = FuncAnimation(fig, update, frames=until_diverged(), init_func=lambda: None,
                              interval=20, save_count=frames, cache_frame_data=False)
    if save is None:
        plt.show()
    else:
        animation.save(save, writer=PillowWriter(fps=20), dpi=75)
    plt.close(fig)
    return history
