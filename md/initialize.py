"""產生初始位置與初始速度。"""

import numpy as np

from md.config import Config

# 格子間距小於這個值時，相鄰粒子會落在 LJ 位能極陡的排斥區，
# 一開始就有巨大的力，能量會瞬間暴衝。
MIN_SPACING = 0.95


def lattice_positions(n: int, box: float) -> np.ndarray:
    """把 n 顆粒子排在正方形格子點上，回傳形狀 (n, 2) 的陣列。

    隨機撒點可能讓兩顆粒子幾乎重疊，排在格子上就能保證最小間距。
    """
    per_side = int(np.ceil(np.sqrt(n)))
    spacing = box / per_side
    if spacing < MIN_SPACING:
        raise ValueError(
            f"密度太高：格子間距只有 {spacing:.2f}，至少要 {MIN_SPACING}。請降低 density。"
        )
    # 加 0.5 讓粒子在格子中央，離牆至少半個間距
    line = (np.arange(per_side) + 0.5) * spacing
    x, y = np.meshgrid(line, line)
    return np.column_stack([x.ravel(), y.ravel()])[:n]


def random_velocities(n: int, temperature: float, rng: np.random.Generator) -> np.ndarray:
    """每顆粒子速率（幾乎）相同、方向隨機，回傳形狀 (n, 2) 的陣列。

    這裡故意不用常態分布。如果一開始就給 Maxwell-Boltzmann 分布，
    之後量到它也不能證明什麼；從「大家速率都一樣」出發，
    最後的分布才真的是碰撞造成的。
    """
    if n < 2:
        raise ValueError("至少需要 2 顆粒子。")
    angle = rng.uniform(0.0, 2.0 * np.pi, n)
    velocities = np.column_stack([np.cos(angle), np.sin(angle)])

    # 扣掉平均速度，讓總動量 sum(m v) = 0，整團氣體才不會往一邊飄。
    # 這會讓速率有一點點差異（大約 10% 以內）
    velocities -= velocities.mean(axis=0)

    # 等比例縮放，讓平均動能 <m v^2 / 2> = k_B T（二維有 2 個自由度）
    current = 0.5 * np.mean(np.sum(velocities**2, axis=1))
    return velocities * np.sqrt(temperature / current)


def initial_state(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """依照設定產生 (位置, 速度)。"""
    rng = np.random.default_rng(cfg.seed)
    positions = lattice_positions(cfg.n, cfg.box)
    velocities = random_velocities(cfg.n, cfg.temperature, rng)
    return positions, velocities
