"""Velocity Verlet 積分，以及粒子撞牆的處理。

對應 README 的理論：第 4 節（Velocity Verlet）、第 5 節（碰撞時刻修正）。
"""

import numpy as np

from md.forces import compute_forces


def reflect_walls(positions, velocities, forces, dt, box, correct=True) -> float:
    """處理撞牆：直接修改位置與速度，回傳這一步牆壁受到的總衝量。

    彈性碰撞只會讓垂直牆面的速度反向，所以粒子的動量變化是 2 m |v|，
    牆壁受到的衝量大小相同，之後用它來算壓力。

    correct=True 時會加上碰撞時刻修正。粒子其實是在這一步的「中途」撞牆，
    撞牆前後受力的時間不一樣長，只把速度反向會少算 a * (2 * after - dt)，
    after 是撞牆後又走了多久。少了這一項，能量誤差會從 dt^2 退化成 dt。
    """
    low = positions < 0.0
    high = positions > box
    hit = low | high
    speed = np.abs(velocities[hit])
    overshoot = np.where(low, -positions, positions - box)[hit]  # 超出牆面的距離

    positions[low] = -positions[low]                # x -> -x
    positions[high] = 2.0 * box - positions[high]   # x -> 2L - x
    velocities[hit] = -velocities[hit]
    if correct:
        after = overshoot / speed
        velocities[hit] += forces[hit] * (2.0 * after - dt)

    # 正常情況一步只會走一點點。反射後還在盒外（或變成 nan）代表數值已經爆掉
    if not np.all((positions >= 0.0) & (positions <= box)):
        raise FloatingPointError("粒子飛出盒子，數值發散了。請把時間步長 dt 調小。")
    return float(2.0 * np.sum(speed))


def velocity_verlet_step(positions, velocities, forces, dt, box, cutoff, correct_walls=True):
    """前進一個時間步，回傳 (位置, 速度, 力, 總位能, 牆壁衝量)。

    先用半步速度 v(t + dt/2) 移動粒子，再用新位置的力補完另外半步：

        v(t + dt/2) = v(t) + a(t) dt / 2
        r(t + dt)   = r(t) + v(t + dt/2) dt
        v(t + dt)   = v(t + dt/2) + a(t + dt) dt / 2

    把第一式代入第二、三式，就是 README 裡的 Velocity Verlet 公式。
    約化單位下 m = 1，所以加速度 a 等於力。
    """
    velocities = velocities + 0.5 * dt * forces
    positions = positions + dt * velocities
    impulse = reflect_walls(positions, velocities, forces, dt, box, correct_walls)
    forces, potential = compute_forces(positions, cutoff)
    velocities = velocities + 0.5 * dt * forces
    return positions, velocities, forces, potential, impulse
