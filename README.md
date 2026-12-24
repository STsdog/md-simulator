# md-simulator

2D molecular dynamics simulator in Python

以 Python 模擬數百顆粒子的運動與碰撞，從牛頓運動定律出發，觀察氣體的巨觀性質如何出現。

![模擬動畫](figures/demo.gif)

## 主要原理與理論依據

### 1. Lennard-Jones 位能

兩顆距離為 $r$ 的粒子之間，位能是

```math
V(r) = 4\varepsilon\left[\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right]
```

- $\varepsilon$ ：位能井的深度，代表吸引力的強弱
- $\sigma$ ：位能為零的距離，可以看成粒子的直徑

$r^{-12}$ 項是靠太近時的強烈排斥， $r^{-6}$ 項是較遠時的凡得瓦吸引力。位能最低點在 $r = 2^{1/6}\sigma \approx 1.12\sigma$ 。

力是位能的負梯度。粒子 $j$ 對粒子 $i$ 的力，以 $`\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j`$ 表示為

```math
\mathbf{F}_{ij} = -\nabla_i V = \frac{24\varepsilon}{r^2}\left[2\left(\frac{\sigma}{r}\right)^{12} - \left(\frac{\sigma}{r}\right)^{6}\right]\mathbf{r}_{ij}
```

由牛頓第三運動定律， $`\mathbf{F}_{ji} = -\mathbf{F}_{ij}`$ ，所以每一對粒子只需要算一次。

### 2. 截斷與平移

距離很遠時力幾乎是零，所以只計算 $`r \lt r_c = 2.5\sigma`$ 的粒子對。為了讓位能在 $r_c$ 處連續，把它整體平移：

```math
V_{\text{cut}}(r) = V(r) - V(r_c) \quad (r \lt r_c), \qquad V_{\text{cut}}(r) = 0 \quad (r \ge r_c)
```

### 3. 約化單位

取 $\sigma$ 、 $\varepsilon$ 、粒子質量 $m$ 與波茲曼常數 $k_B$ 都等於 1。長度以 $\sigma$ 為單位、溫度以 $\varepsilon/k_B$ 為單位、時間以 $\sigma\sqrt{m/\varepsilon}$ 為單位。

以氬氣為例（ $\sigma \approx 3.4$ Å， $\varepsilon/k_B \approx 120$ K），程式裡的 $T = 1$ 大約是 120 K，時間 1 大約是 2.2 ps。

### 4. Velocity Verlet 積分

已知時刻 $t$ 的位置 $\mathbf{r}$ 、速度 $\mathbf{v}$ 與加速度 $\mathbf{a} = \mathbf{F}/m$ ，前進一個時間步 $\Delta t$ ：

```math
\mathbf{r}(t+\Delta t) = \mathbf{r}(t) + \mathbf{v}(t)\Delta t + \frac{1}{2}\mathbf{a}(t)\Delta t^2
```

```math
\mathbf{v}(t+\Delta t) = \mathbf{v}(t) + \frac{1}{2}\left[\mathbf{a}(t) + \mathbf{a}(t+\Delta t)\right]\Delta t
```

這是二階方法，能量誤差與 $\Delta t^2$ 成正比，而且長時間模擬時總能量不會持續漂移。

### 5. 撞牆與碰撞時刻修正

粒子與牆做彈性碰撞，垂直牆面的速度反向，平行牆面的速度不變。

粒子其實是在一個時間步的中途撞牆。設撞牆前經過 $\tau$ ，撞牆後還剩 $\tau' = \Delta t - \tau$ ，這一步內的加速度 $a$ 近似不變，則正確的末速度是

```math
v_{\text{true}} = -(v + a\tau) + a\tau'
```

如果只是把 Velocity Verlet 的半步速度反向，會得到

```math
v_{\text{simple}} = -\left(v + \frac{1}{2}a\Delta t\right) + \frac{1}{2}a\Delta t = -v
```

兩者相差

```math
v_{\text{true}} - v_{\text{simple}} = a(\tau' - \tau) = a(2\tau' - \Delta t)
```

這個誤差與 $\Delta t$ 的一次方成正比，會破壞整體的二階精度，所以程式在每次撞牆時補上這一項。

### 6. 能量、溫度與壓力

總能量是動能與位能的和，沒有外力作功時應該守恆：

```math
E = K + U = \sum_i \frac{1}{2}m v_i^2 + \sum_{i \lt j} V_{\text{cut}}(r_{ij})
```

由能量均分定理，每個自由度平均分到 $\frac{1}{2}k_B T$ 。二維有 2 個自由度，所以

```math
k_B T = \frac{1}{N}\sum_i \frac{1}{2}m v_i^2
```

二維的壓力是單位長度的牆所受的力。粒子每次撞牆給牆的衝量是 $`2m\left|v_\perp\right|`$ ，在時間 $t$ 內對周長 $4L$ 的牆累積起來：

```math
P = \frac{1}{4Lt}\sum_{\text{collisions}} 2m\left|v_\perp\right|
```

## 安裝與使用方式

需要 Python 3.12 以上。

```
git clone https://github.com/STsdog/md-simulator.git
cd md-simulator
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

macOS 與 Linux 請把啟用虛擬環境的那一行換成 `source .venv/bin/activate`。

```
python main.py                                  # 開視窗播放模擬
python main.py --density 0.5 --temperature 2    # 改變密度與溫度
python main.py --save figures/demo.gif          # 存成 GIF
python experiments/energy_check.py              # 能量守恆檢查
```

`python main.py --help` 會列出所有參數。

## 執行成果

### 能量守恆

![能量守恆檢查](figures/energy_conservation.png)

- **左圖**：400 顆粒子、密度 0.3、 $\Delta t = 0.002$ ，共 10000 步。粒子離開初始的格子點後互相吸引靠近，位能下降、動能上升，但總能量的偏差每顆粒子不超過 $1.7\times10^{-4}$ ，大約是動能的萬分之一。
- **右圖**：時間步長縮小時的能量誤差，每一點是 30 次模擬的平均。只把速度反向時，誤差約與 $\Delta t^{1.0}$ 成正比；加上碰撞時刻修正後約為 $\Delta t^{1.8}$ ，接近理論的二階。在 $\Delta t = 0.002$ 時，誤差減少為原本的九分之一。

## 程式架構

| 檔案 | 功能 | 對應的理論 |
| --- | --- | --- |
| `main.py` | 讀取參數、播放動畫或存成 GIF | |
| `md/config.py` | 模擬參數 | 約化單位（第 3 節） |
| `md/initialize.py` | 格子點位置、方向隨機的初始速度、總動量歸零 | 溫度的定義（第 6 節） |
| `md/forces.py` | 找出交互作用的粒子對，計算力與位能 | Lennard-Jones 位能與截斷（第 1、2 節） |
| `md/integrator.py` | 前進一個時間步、處理撞牆 | Velocity Verlet 與碰撞時刻修正（第 4、5 節） |
| `md/measure.py` | 由速度計算動能與溫度 | 能量均分定理（第 6 節） |
| `md/simulation.py` | 重複「移動 → 撞牆 → 算力 → 更新速度」 | |
| `md/visualize.py` | 動畫與畫圖 | |
| `experiments/energy_check.py` | 驗證能量守恆與積分精度 | 第 4、5、6 節 |
