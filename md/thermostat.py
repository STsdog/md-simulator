"""溫度控制：縮放速度，讓系統維持在指定的溫度。

對應 README 的理論：第 7 節（溫度控制）。
"""

from collections.abc import Callable

import numpy as np

from md.measure import temperature


def rescale(velocities: np.ndarray, target: float) -> np.ndarray:
    """把所有速度乘上同一個倍率，讓溫度剛好等於 target。

    溫度與 v^2 成正比，所以速度要乘 sqrt(T_target / T_now)。
    每顆粒子的倍率相同，因此方向與速度分布的「形狀」都不會改變。
    """
    return velocities * np.sqrt(target / temperature(velocities))


def linear_cooling(start: float, end: float, duration: float) -> Callable[[float], float]:
    """回傳「時間 -> 目標溫度」的函數：在 duration 內等速從 start 變到 end，之後維持 end。"""

    def target(time):
        progress = min(time / duration, 1.0)
        return start + (end - start) * progress

    return target
