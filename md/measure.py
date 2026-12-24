"""由粒子的速度計算巨觀物理量。"""

import numpy as np


def kinetic_energy(velocities) -> float:
    """總動能 K = sum(m v^2 / 2)。"""
    return float(0.5 * np.sum(velocities**2))


def temperature(velocities) -> float:
    """溫度 T = K / N。

    能量均分定理：每個自由度平均分到 k_B T / 2，
    二維有 2 個自由度，所以 K = N k_B T。
    """
    return kinetic_energy(velocities) / len(velocities)
