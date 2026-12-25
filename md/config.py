"""模擬參數。

全部採用約化單位：以 LJ 的 sigma 為長度單位、epsilon 為能量單位、
粒子質量 m 為質量單位，並令 k_B = 1。所以程式裡看不到 sigma、epsilon、m，
它們的數值都是 1。時間單位是 sigma * sqrt(m / epsilon)。

對應 README 的理論：第 3 節（約化單位）。
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    n: int = 400              # 粒子數 N
    density: float = 0.2      # 數量密度 rho = N / A
    temperature: float = 1.0  # 初始溫度 T
    dt: float = 0.002         # 時間步長
    cutoff: float = 2.5       # 截斷半徑 r_c，超過這個距離就不算力
    seed: int = 0             # 亂數種子，相同種子會得到相同的模擬

    @property
    def box(self) -> float:
        """正方形盒子的邊長 L = sqrt(N / rho)。"""
        return float(np.sqrt(self.n / self.density))
