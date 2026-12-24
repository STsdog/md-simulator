"""由粒子的狀態計算巨觀物理量，以及拿來對照的理論公式。"""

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
