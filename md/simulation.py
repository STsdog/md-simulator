"""把初始化、力、積分與溫度控制串成完整的模擬迴圈。"""

from collections.abc import Callable, Iterator
from typing import NamedTuple

import numpy as np

from md.config import Config
from md.forces import compute_forces
from md.initialize import initial_state
from md.integrator import velocity_verlet_step
from md.measure import kinetic_energy
from md.thermostat import rescale


class Snapshot(NamedTuple):
    """某一時刻的系統狀態。"""

    time: float
    positions: np.ndarray   # 形狀 (N, 2)
    velocities: np.ndarray  # 形狀 (N, 2)
    kinetic: float          # 總動能 K
    potential: float        # 總位能 U
    wall_impulse: float     # 從 t = 0 累積到現在，牆壁受到的總衝量

    @property
    def total(self) -> float:
        """總能量 E = K + U，沒有外力作功時應該守恆。"""
        return self.kinetic + self.potential


def simulate(
    cfg: Config, every: int = 1, hold_temperature: bool = False, correct_walls: bool = True,
    schedule: Callable[[float], float] | None = None,
) -> Iterator[Snapshot]:
    """逐步產生模擬狀態：先給 t = 0，之後每 every 步給一次，不會自己停。

    hold_temperature=False：孤立系統，總能量守恆，溫度會自己變化。
    hold_temperature=True ：每一步都把溫度調回 cfg.temperature，總能量不守恆。
    schedule=函數          ：每一步都把溫度調成 schedule(目前時間)，用來降溫或升溫。
    """
    if hold_temperature and schedule is None:
        def schedule(time):
            return cfg.temperature

    positions, velocities = initial_state(cfg)
    forces, potential = compute_forces(positions, cfg.cutoff)
    wall_impulse = 0.0
    step = 0
    while True:
        yield Snapshot(
            step * cfg.dt, positions, velocities,
            kinetic_energy(velocities), potential, wall_impulse,
        )
        for _ in range(every):
            step += 1
            positions, velocities, forces, potential, impulse = velocity_verlet_step(
                positions, velocities, forces, cfg.dt, cfg.box, cfg.cutoff, correct_walls
            )
            wall_impulse += impulse
            if schedule is not None:
                velocities = rescale(velocities, schedule(step * cfg.dt))
