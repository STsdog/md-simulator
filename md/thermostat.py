"""溫度控制：縮放速度，讓系統維持在指定的溫度。"""

import numpy as np

from md.measure import temperature


def rescale(velocities: np.ndarray, target: float) -> np.ndarray:
    """把所有速度乘上同一個倍率，讓溫度剛好等於 target。

    溫度與 v^2 成正比，所以速度要乘 sqrt(T_target / T_now)。
    每顆粒子的倍率相同，因此方向與速度分布的「形狀」都不會改變。
    """
    return velocities * np.sqrt(target / temperature(velocities))
