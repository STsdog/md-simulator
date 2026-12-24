"""主程式：跑一次模擬並顯示動畫。

    python main.py                              用預設參數，開視窗播放
    python main.py --density 0.5 --temperature 2
    python main.py --save figures/demo.gif      不開視窗，直接存成 GIF
"""

import argparse

import numpy as np

from md.config import Config
from md.visualize import animate


def parse_args():
    default = Config()
    parser = argparse.ArgumentParser(description="二維 Lennard-Jones 氣體的分子動力學模擬")
    parser.add_argument("--n", type=int, default=default.n, help="粒子數")
    parser.add_argument("--density", type=float, default=default.density, help="數量密度 N/A")
    parser.add_argument("--temperature", type=float, default=default.temperature, help="初始溫度")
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

    time, _, _, total = animate(cfg, args.steps_per_frame, args.frames, args.save)

    drift = np.abs(total - total[0]).max()
    print(f"模擬時間 {time[-1]:.2f}，平均每顆粒子的總能量 {total[0]:.4f}，最大偏差 {drift:.1e}")
    if args.save:
        print(f"已存檔：{args.save}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"錯誤：{error}")
