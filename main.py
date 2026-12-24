"""主程式：跑一次模擬並顯示動畫。

    python main.py                              用預設參數，開視窗播放
    python main.py --density 0.5 --temperature 2
    python main.py --hold-temperature           把溫度固定在設定值
    python main.py --save figures/demo.gif      不開視窗，直接存成 GIF
"""

import argparse

import numpy as np

from md.config import Config
from md.measure import temperature, wall_pressure
from md.visualize import animate


def parse_args():
    default = Config()
    parser = argparse.ArgumentParser(description="二維 Lennard-Jones 氣體的分子動力學模擬")
    parser.add_argument("--n", type=int, default=default.n, help="粒子數")
    parser.add_argument("--density", type=float, default=default.density, help="數量密度 N/A")
    parser.add_argument("--temperature", type=float, default=default.temperature, help="初始溫度")
    parser.add_argument("--hold-temperature", action="store_true", help="把溫度固定在設定值")
    parser.add_argument("--dt", type=float, default=default.dt, help="時間步長")
    parser.add_argument("--seed", type=int, default=default.seed, help="亂數種子")
    parser.add_argument("--steps-per-frame", type=int, default=20, help="每格動畫前進幾步")
    parser.add_argument("--frames", type=int, default=120, help="存成 GIF 時的總格數")
    parser.add_argument("--save", metavar="檔名.gif", help="存成 GIF，不開視窗")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config(n=args.n, density=args.density, temperature=args.temperature,
                 dt=args.dt, seed=args.seed)
    print(f"粒子數 {cfg.n}，盒子邊長 {cfg.box:.2f}，密度 {cfg.density}，dt = {cfg.dt}")

    states = animate(cfg, args.steps_per_frame, args.frames, args.save, args.hold_temperature)
    if args.save:
        print(f"已存檔：{args.save}")
    report(cfg, states, args.hold_temperature)


def report(cfg, states, hold_temperature):
    """印出能量守恆的情況，以及後半段的溫度與壓力（前半段還沒達到平衡）。"""
    print(f"模擬時間 {states[-1].time:.2f}")
    if not hold_temperature:
        total = np.array([s.total for s in states]) / cfg.n
        drift = np.abs(total - total[0]).max()
        print(f"平均每顆粒子的總能量 {total[0]:.4f}，最大偏差 {drift:.1e}")

    second_half = states[len(states) // 2:]
    start, end = second_half[0], second_half[-1]
    if end.time > start.time:
        t = np.mean([temperature(s.velocities) for s in second_half])
        p = wall_pressure(end.wall_impulse - start.wall_impulse, end.time - start.time, cfg.box)
        print(f"後半段平均：溫度 T = {t:.3f}，壓力 P = {p:.4f}，"
              f"PA/NkT = {p / (cfg.density * t):.3f}（理想氣體是 1）")
        if end.time < 40.0:
            print("模擬時間還不長，撞牆次數少，壓力只能參考。要準確的數值請用 experiments/ideal_gas.py")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"錯誤：{error}")
