"""cell list：只檢查附近的粒子，把找粒子對的計算量從 O(N^2) 降到接近 O(N)。

把盒子切成邊長等於截斷半徑的格子。距離小於截斷半徑的兩顆粒子，
一定在同一格或相鄰的格子裡，其他格子完全不用檢查。
密度固定時每格的粒子數也固定，所以總計算量與 N 成正比。

對應 README 的理論：第 10 節（cell list 演算法）。
"""

import numpy as np

# 每格只跟自己和「一半」的鄰居配對。另外四個方向會由對方那一格負責，
# 這樣每一對格子只處理一次，不會重複。
HALF_NEIGHBORS = [(0, 0), (1, 0), (0, 1), (1, 1), (1, -1)]


def cell_pairs(positions: np.ndarray, cutoff: float) -> tuple[np.ndarray, np.ndarray]:
    """找出所有距離小於 cutoff 的粒子對 (i, j)，每對只列一次。"""
    cell = (positions // cutoff).astype(np.intp)  # 每顆粒子在第幾行、第幾列的格子
    # 四周多留一圈空格子，邊緣的格子找鄰居時就不會超出範圍
    rows = cell[:, 0].max() + 3
    width = cell[:, 1].max() + 3
    cell_id = (cell[:, 0] + 1) * width + cell[:, 1] + 1

    # 依格子編號排序後，同一格的粒子會排在一起：
    # 第 c 格的粒子是 order[start[c]], order[start[c] + 1], ..., 共 count[c] 顆
    order = np.argsort(cell_id, kind="stable")
    count = np.bincount(cell_id, minlength=rows * width)
    start = np.cumsum(count) - count
    sorted_id = cell_id[order]
    slots = np.arange(len(positions))  # 排序後的位置

    first, second = [], []
    for dx, dy in HALF_NEIGHBORS:
        neighbor = sorted_id + dx * width + dy
        partners = count[neighbor]  # 每顆粒子在這個鄰居格子裡有幾個配對對象

        # 每顆粒子重複 partners 次，配上鄰居格子裡的第 0, 1, 2, ... 顆
        a = np.repeat(slots, partners)
        nth = np.arange(len(a)) - np.repeat(np.cumsum(partners) - partners, partners)
        b = np.repeat(start[neighbor], partners) + nth
        if dx == dy == 0:  # 同一格裡，每對只留一次，並去掉自己對自己
            keep = a < b
            a, b = a[keep], b[keep]
        first.append(a)
        second.append(b)

    i = order[np.concatenate(first)]
    j = order[np.concatenate(second)]
    close = np.sum((positions[i] - positions[j]) ** 2, axis=1) < cutoff**2
    return i[close], j[close]
