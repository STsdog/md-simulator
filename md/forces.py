"""Lennard-Jones 位能與力（O(N^2) 版本：檢查所有粒子對）。

    V(r) = 4 [ r^-12 - r^-6 ]
    F_ij = 24 [ 2 r^-12 - r^-6 ] / r^2 * (r_i - r_j)
"""

import numpy as np


def lj_potential(r2):
    """由距離平方 r2 算 LJ 位能。用 r^2 可以省去開根號。"""
    inv6 = 1.0 / r2**3
    return 4.0 * (inv6**2 - inv6)


def all_pairs(positions: np.ndarray, cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    """找出所有距離小於 cutoff 的粒子對 (i, j)，每對只列一次。

    x[:, None] - x 會一次算出 N x N 的座標差矩陣，取代兩層 Python 迴圈。
    """
    x, y = positions[:, 0], positions[:, 1]
    dx = x[:, None] - x
    dy = y[:, None] - y
    i, j = np.nonzero(dx**2 + dy**2 < cutoff**2)
    once = i < j  # 去掉自己對自己 (i = j)，以及重複的 (j, i)
    return i[once], j[once]


def forces_from_pairs(positions, i, j, cutoff):
    """由粒子對 (i, j) 算出每顆粒子的合力與系統總位能。

    回傳 (forces, potential)，forces 的形狀是 (N, 2)。
    """
    n = len(positions)
    dr = positions[i] - positions[j]
    r2 = np.sum(dr**2, axis=1)
    inv6 = 1.0 / r2**3

    # 截斷平移：減去 V(r_c)，讓位能在截斷處剛好是 0，不會突然跳一階
    potential = np.sum(lj_potential(r2) - lj_potential(cutoff**2))

    pair_force = (24.0 * (2.0 * inv6**2 - inv6) / r2)[:, None] * dr

    # 牛頓第三運動定律：i 受力 +F，j 受力 -F
    forces = np.empty((n, 2))
    for axis in range(2):
        f = pair_force[:, axis]
        forces[:, axis] = np.bincount(i, f, n) - np.bincount(j, f, n)
    return forces, float(potential)


def pair_virial(positions, cutoff) -> float:
    """維里 W = sum(r_ij . F_ij)，用來算壓力。

    F_ij 與 r_ij 平行，內積化簡後是 24 [ 2 r^-12 - r^-6 ]：排斥為正、吸引為負。
    """
    i, j = all_pairs(positions, cutoff)
    inv6 = 1.0 / np.sum((positions[i] - positions[j]) ** 2, axis=1) ** 3
    return float(np.sum(24.0 * (2.0 * inv6**2 - inv6)))


def compute_forces(positions, cutoff):
    """算出每顆粒子的合力與系統總位能。"""
    i, j = all_pairs(positions, cutoff)
    return forces_from_pairs(positions, i, j, cutoff)
