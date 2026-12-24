"""比較三種算力方法的速度，產生 figures/benchmark.png。

1. 純 Python 迴圈：一對一對檢查，O(N^2)
2. NumPy 向量化  ：同樣檢查所有粒子對，O(N^2)，但運算交給編譯好的程式
3. cell list     ：只檢查相鄰格子，接近 O(N)
"""

import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # 讓這支腳本不管從哪裡執行都找得到 md 套件

import matplotlib.pyplot as plt
import numpy as np

from md.cell_list import cell_pairs
from md.config import Config
from md.forces import all_pairs, forces_from_pairs
from md.initialize import lattice_positions
from md.visualize import style_axes

CUTOFF = Config.cutoff
DENSITY = Config.density
REPEATS = 7  # 每個大小重複量幾次，取最快的一次，避免被其他程式干擾


def loop_forces(positions, cutoff):
    """用兩層 Python 迴圈算力，只用來當作比較的基準。"""
    n = len(positions)
    points = positions.tolist()
    forces = [[0.0, 0.0] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            dx = points[i][0] - points[j][0]
            dy = points[i][1] - points[j][1]
            r2 = dx * dx + dy * dy
            if r2 < cutoff**2:
                inv6 = 1.0 / r2**3
                f = 24.0 * (2.0 * inv6**2 - inv6) / r2
                forces[i][0] += f * dx
                forces[i][1] += f * dy
                forces[j][0] -= f * dx
                forces[j][1] -= f * dy
    return np.array(forces)


def all_pairs_forces(positions, cutoff):
    return forces_from_pairs(positions, *all_pairs(positions, cutoff), cutoff)[0]


def cell_list_forces(positions, cutoff):
    return forces_from_pairs(positions, *cell_pairs(positions, cutoff), cutoff)[0]


# (名稱, 函數, 要測的粒子數, 顏色, 標記)
METHODS = [
    ("Python loops", loop_forces, [50, 100, 200, 400, 800], "#f47230", "s"),
    ("NumPy, all pairs", all_pairs_forces, [50, 100, 200, 400, 800, 1600, 3200], "#00b894", "^"),
    ("NumPy, cell list", cell_list_forces,
     [50, 100, 200, 400, 800, 1600, 3200, 6400, 12800, 25600], "#257de0", "o"),
]


def test_positions(n):
    """在格子點附近隨機移動一點，模擬氣體中粒子的位置，又不會重疊。"""
    box = float(np.sqrt(n / DENSITY))
    rng = np.random.default_rng(n)
    jitter = rng.uniform(-0.5, 0.5, (n, 2))
    return lattice_positions(n, box) + jitter


def best_time(function, positions):
    """重複執行，回傳最短的一次所花的毫秒數。"""
    times = []
    for _ in range(REPEATS):
        start = perf_counter()
        function(positions, CUTOFF)
        times.append(perf_counter() - start)
    return 1000.0 * min(times)


def main():
    # 先確認三種方法算出來的力相同，比較速度才有意義
    positions = test_positions(400)
    expected = loop_forces(positions, CUTOFF)
    assert np.allclose(all_pairs_forces(positions, CUTOFF), expected)
    assert np.allclose(cell_list_forces(positions, CUTOFF), expected)
    print("三種方法算出的力相同。量測時間中……")

    fig, ax = plt.subplots(figsize=(8.5, 5.6), layout="constrained")
    style_axes(ax)
    results = {}
    for name, function, sizes, color, marker in METHODS:
        times = np.array([best_time(function, test_positions(n)) for n in sizes])
        results[name] = dict(zip(sizes, times))
        # 粒子數大的那幾點才看得出真正的成長趨勢，小系統的時間多半花在固定的額外工作
        slope = np.polyfit(np.log(sizes[-4:]), np.log(times[-4:]), 1)[0]
        ax.loglog(sizes, times, color=color, marker=marker, markersize=8, linewidth=2,
                  label=f"{name}: time ~ N^{slope:.1f}")
        print(f"{name}：時間與 N 的 {slope:.2f} 次方成正比")

    ax.set(xlabel="number of particles N", ylabel="time per force calculation (ms)",
           title="Cost of one force calculation")
    ax.legend(frameon=False, loc="upper left")

    loops, pairs, cells = results.values()
    print("\n  粒子數   Python 迴圈   NumPy 全配對   cell list （毫秒）")
    for n in cells:
        row = [f"{r[n]:10.3f}" if n in r else "         -" for r in (loops, pairs, cells)]
        print(f"  {n:6d}  {row[0]}    {row[1]}  {row[2]}")
    print(f"\nN = 800 ：cell list 比 Python 迴圈快 {loops[800] / cells[800]:.0f} 倍")
    print(f"N = 3200：cell list 比 NumPy 全配對快 {pairs[3200] / cells[3200]:.0f} 倍")

    output = ROOT / "figures" / "benchmark.png"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"已存檔：{output}")


if __name__ == "__main__":
    main()
