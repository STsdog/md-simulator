"""由粒子的狀態計算巨觀物理量，以及拿來對照的理論公式。

對應 README 的理論：第 6 節（能量、溫度、壓力）、第 8 節（速率分布）、第 12 節（凝結）。
"""

import numpy as np

from md.cell_list import cell_pairs


def kinetic_energy(velocities) -> float:
    """總動能 K = sum(m v^2 / 2)。"""
    return float(0.5 * np.sum(velocities**2))


def temperature(velocities) -> float:
    """溫度 T = K / N。

    能量均分定理：每個自由度平均分到 k_B T / 2，
    二維有 2 個自由度，所以 K = N k_B T。
    """
    return kinetic_energy(velocities) / len(velocities)


def wall_pressure(impulse, duration, box) -> float:
    """由撞牆量壓力：P = 牆受到的總衝量 / (周長 4L * 時間)。"""
    return impulse / (4.0 * box * duration)


def virial_pressure(kinetic, virial, box) -> float:
    """由維里定理算壓力：P = (K + W / 2) / L^2，其中 W = sum(r_ij . F_ij)。

    和 wall_pressure 是同一個物理量的兩種算法。撞牆的次數有限，數值會跳動；
    維里定理用到所有粒子對，雜訊小很多，可以拿來互相檢查。
    """
    return (kinetic + 0.5 * virial) / box**2


def maxwell_boltzmann(speed, temperature):
    """二維 Maxwell-Boltzmann 速率分布 f(v) = (v / T) exp(-v^2 / 2T)。"""
    return speed / temperature * np.exp(-(speed**2) / (2.0 * temperature))


def is_condensed(positions, radius=1.5, min_neighbors=4):
    """判斷每顆粒子是否屬於凝結的團塊，回傳長度 N 的布林陣列。

    液體裡的粒子緊鄰彼此，二維最密排列時每顆有 6 個鄰居；氣體裡則很少超過 1、2 個。
    距離 radius 以內有 min_neighbors 個以上的鄰居，就算是凝結的粒子。
    """
    i, j = cell_pairs(positions, radius)
    n = len(positions)
    neighbors = np.bincount(i, minlength=n) + np.bincount(j, minlength=n)
    return neighbors >= min_neighbors
