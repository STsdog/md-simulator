# 從碰撞到氣體定律：以 Python 實作二維分子動力學模擬器

From Collisions to Gas Laws: A 2D Molecular Dynamics Simulator in Python

![模擬動畫](figures/demo.gif)

## 程式功能與目的

普通化學裡的理想氣體定律，以及速率分布、凡得瓦方程式，都是大量分子運動的統計結果，只看公式不容易理解它們怎麼來的。這個專題從牛頓運動定律出發，只告訴電腦「兩顆粒子之間有什麼力」，再從模擬中**量**出這些定律，而不是把公式套進去。

### 想解決的問題

1. **微觀如何連到巨觀**：只有粒子的碰撞，能不能得到 Maxwell-Boltzmann 分布和理想氣體定律？
2. **理想氣體什麼時候失效**：在不同的溫度下，密度多高時誤差會超過 5%？凡得瓦方程式能改善多少？
3. **計算效率**：兩兩計算受力的時間與 $N^2$ 成正比，要怎麼模擬更多粒子？

### 主要功能

- 模擬數百到數千顆粒子的運動，即時顯示動畫與能量變化，也能存成 GIF
- 可以調整粒子數、密度、溫度，也可以固定溫度或慢慢降溫
- 量測溫度、壓力、速率分布與凝結比例
- 六個可以重現的實驗，用來驗證理論、與文獻比較，以及測量程式的速度

### 主要結果

| 問題 | 結果 |
| --- | --- |
| 總能量守恆嗎？ | 10000 步之後，偏差約為動能的萬分之一 |
| 速率分布符合理論嗎？ | 平均速率與 Maxwell-Boltzmann 理論相差不到 1% |
| 理想氣體何時失效？ | 溫度 0.8、1.4、4.0 時，分別在密度約 0.04、0.17–0.18、0.05 時誤差超過 5% |
| 凡得瓦方程式改善多少？ | 平均誤差從約 17% 降到約 2% |
| 可以算多快？ | cell list 讓計算時間從 $N^2$ 降為 $N$ ，800 顆粒子時比 Python 迴圈快約 100 倍 |
| 氣體會凝結嗎？ | 會，一半粒子凝結的溫度約 0.44–0.45，接近文獻的臨界溫度 0.459 |

表中的數值都是約化單位，定義在下面第 3 節。

## 主要原理與理論依據

### 符號說明

| 符號 | 意義 |
| --- | --- |
| $N$ | 粒子數 |
| $L$ 、 $A = L^2$ | 正方形盒子的邊長、面積 |
| $\rho = N/A$ | 數量密度 |
| $m$ | 粒子質量 |
| $\mathbf{r}_i$ 、 $\mathbf{v}_i$ | 第 $i$ 顆粒子的位置、速度 |
| $r$ | 兩顆粒子的距離 |
| $\varepsilon$ 、 $\sigma$ | Lennard-Jones 位能的深度、長度尺度 |
| $r_c$ | 截斷半徑 |
| $\Delta t$ | 時間步長 |
| $K$ 、 $U$ 、 $E$ | 總動能、總位能、總能量 |
| $T$ 、 $P$ | 溫度、壓力（二維，單位長度的力） |
| $k_B$ | 波茲曼常數 |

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

另一個算法是維里定理，用所有粒子對的力來算，二維時是

```math
PA = K + \frac{1}{2}\sum_{i \lt j} \mathbf{r}_{ij}\cdot\mathbf{F}_{ij}
```

其中 $A = L^2$ 。兩種算法的長時間平均應該相同，所以可以互相檢查。

### 7. 溫度控制

孤立系統的總能量守恆，但位能與動能會互相轉換，所以溫度會自己改變。要固定在目標溫度 $T_0$ 時，每一步把所有速度乘上同一個倍率：

```math
\mathbf{v}_i \rightarrow \mathbf{v}_i\sqrt{\frac{T_0}{T}}
```

### 8. Maxwell-Boltzmann 速率分布

達到熱平衡時，二維氣體的速率 $v$ 的機率密度是

```math
f(v) = \frac{mv}{k_B T}\exp\left(-\frac{mv^2}{2k_B T}\right)
```

由這個分布可以算出平均速率 $`\langle v\rangle = \sqrt{\pi k_B T/2m}`$ ，以及 $`\langle v^4\rangle/\langle v^2\rangle^2 = 2`$ 。如果所有粒子的速率都相同，後面這個比值是 1，所以可以用它判斷離熱平衡還有多遠。

### 9. 理想氣體定律與第二維里係數

二維的理想氣體定律是 $PA = Nk_B T$ 。真實氣體的偏離可以用密度 $\rho = N/A$ 展開：

```math
\frac{PA}{Nk_B T} = 1 + B_2(T)\rho + \cdots
```

```math
B_2(T) = -\pi\int_0^\infty \left[e^{-V_{\text{cut}}(r)/k_B T} - 1\right] r\mathrm{d}r
```

低溫時吸引力比較重要， $B_2$ 是負的，壓力比理想氣體小；高溫時粒子的體積比較重要， $B_2$ 是正的，壓力比理想氣體大。 $B_2 = 0$ 的溫度叫做波以耳溫度，這時氣體在低密度下最接近理想氣體。

### 10. cell list 演算法

只有距離小於 $r_c$ 的粒子對才需要算力。直接檢查所有粒子對，要檢查 $N(N-1)/2$ 次，計算量是 $O(N^2)$ 。

cell list 把盒子切成邊長 $r_c$ 的格子。距離小於 $r_c$ 的兩顆粒子一定在同一格或相鄰的格子，所以每顆粒子只要檢查周圍 9 格。密度 $\rho$ 固定時，每格平均有 $`\rho r_c^2`$ 顆粒子，需要檢查的次數大約是

```math
\frac{N}{2}\cdot 9\rho r_c^2 \propto N
```

計算量因此從 $O(N^2)$ 降為 $O(N)$ ，而且找到的粒子對完全相同，不是近似。

### 11. 凡得瓦方程式

凡得瓦方程式在理想氣體定律中加入兩個修正： $a$ 代表吸引力讓壓力變小， $b$ 代表每顆粒子占掉的面積。二維的形式是

```math
\left(P + a\rho^2\right)\left(1 - b\rho\right) = \rho k_B T
```

改寫成

```math
\frac{PA}{Nk_B T} = \frac{1}{1 - b\rho} - \frac{a\rho}{k_B T}
```

由 $a$ 、 $b$ 可以推算氣體開始能夠凝結的臨界溫度與臨界密度：

```math
k_B T_c = \frac{8a}{27b}, \qquad \rho_c = \frac{1}{3b}
```

### 12. 氣體的凝結

溫度降低時，粒子的動能不足以掙脫彼此的吸引力，就會聚集成團。低於臨界溫度 $T_c$ 時，系統會分成兩個部分：稀疏的氣體，以及緊密的液滴。

要分辨這兩個部分，可以看每顆粒子的鄰居數。二維最密排列時每顆粒子有 6 個鄰居，氣體裡則很少。本專案把距離 $1.5\sigma$ 以內有 4 個以上鄰居的粒子算作凝結的粒子。

## 安裝與使用方式

**執行環境**：Python 3.12 以上。在 Windows 與 Linux 上測試過，macOS 應該也可以執行，但沒有測試。

**必要套件**（版本列在 `requirements.txt`）：

- NumPy：陣列與向量化運算
- SciPy：曲線擬合、數值積分、求根
- Matplotlib：畫圖與動畫（存成 GIF 時會用到它附帶安裝的 Pillow）

**安裝步驟**（Windows PowerShell）：

```
git clone https://github.com/STsdog/md-simulator.git
cd md-simulator
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

macOS 與 Linux 請把啟用虛擬環境的那一行換成 `source .venv/bin/activate`。PowerShell 如果顯示「已停用指令碼執行」，先執行 `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`。

**操作方式**：

```
python main.py                                  # 開視窗播放模擬
python main.py --density 0.5 --temperature 2    # 改變密度與溫度
python main.py --hold-temperature               # 把溫度固定在設定值
python main.py --save figures/demo.gif          # 存成 GIF

# 慢慢降溫，看氣體凝結成液滴
python main.py --n 1000 --dt 0.005 --steps-per-frame 100 --cool-to 0.4
```

常用的參數如下，`python main.py --help` 會列出全部：

| 參數 | 意義 | 預設值 |
| --- | --- | --- |
| `--n` | 粒子數 | 400 |
| `--density` | 密度 | 0.2 |
| `--temperature` | 初始溫度 | 1.0 |
| `--dt` | 時間步長 | 0.002 |
| `--hold-temperature` | 把溫度固定在初始溫度 | 不固定 |
| `--cool-to` | 從初始溫度慢慢變到這個溫度 | 不變溫 |
| `--steps-per-frame` | 每格動畫前進幾步，越大播放越快 | 20 |
| `--save` | 存成 GIF，不開視窗 | 開視窗 |

關閉視窗後，終端機會印出這次模擬的摘要：

```
> python main.py --hold-temperature
粒子數 400，盒子邊長 44.72，密度 0.2，dt = 0.002
模擬時間 21.48
後半段平均：溫度 T = 1.000，壓力 P = 0.1968，PA/NkT = 0.984（理想氣體是 1）
模擬時間還不長，撞牆次數少，壓力只能參考。要準確的數值請用 experiments/ideal_gas.py
```

六個實驗各自獨立，圖會存到 `figures/`。標示「平行」的實驗會用上所有 CPU 核心。下表是在 2 個核心的電腦上的時間，核心越多，平行的實驗越快：

| 指令 | 內容 | 時間 |
| --- | --- | --- |
| `python experiments/energy_check.py` | 能量守恆與積分精度 | 約 1 分鐘 |
| `python experiments/maxwell_boltzmann.py` | 速率分布與理論比較 | 不到 1 分鐘（平行） |
| `python experiments/ideal_gas.py` | 理想氣體定律在哪裡失效 | 約 4 分鐘（平行） |
| `python experiments/benchmark.py` | 三種算力方法的速度比較 | 幾秒鐘 |
| `python experiments/van_der_waals.py` | 擬合凡得瓦方程式 | 約 6 分鐘（平行） |
| `python experiments/condensation.py` | 降溫時的凝結 | 約 25 分鐘（平行） |

不同電腦跑出來的數字會有小差異。分子系統是混沌的，浮點數捨入的微小差別會被碰撞放大，但統計結果不受影響。

## 執行成果

### 能量守恆

![能量守恆檢查](figures/energy_conservation.png)

- **左圖**：400 顆粒子、密度 0.3、 $\Delta t = 0.002$ ，共 10000 步。粒子離開初始的格子點後互相吸引靠近，位能下降、動能上升，但總能量的偏差每顆粒子只有 $10^{-4}$ 左右，大約是動能的萬分之一。
- **右圖**：時間步長縮小時的能量誤差，每一點是 30 次模擬的平均。只把速度反向時，誤差約與 $\Delta t^{1.0}$ 成正比；加上碰撞時刻修正後約為 $\Delta t^{1.8}$ ，接近理論的二階。在 $\Delta t = 0.002$ 時，誤差減少為原本的九分之一。

### 速率分布

![速率分布](figures/maxwell_boltzmann.png)

一開始每顆粒子的速率幾乎相同（左圖），過程中不控制溫度，也沒有用到任何分布公式。碰撞約 10 個時間單位後，速率分布與相同溫度的 Maxwell-Boltzmann 理論曲線吻合（中圖），平均速率與理論值相差不到 1%。右圖的 $`\langle v^4\rangle/\langle v^2\rangle^2`$ 從 1 上升到理論值 2 附近，可以看出系統逐漸達到熱平衡。圖中的資料合併了 12 次初始方向不同的模擬。

### 理想氣體定律在哪裡失效

![理想氣體定律](figures/ideal_gas.png)

固定三個溫度，量測 9 個密度的 $`PA/Nk_BT`$ 。以偏離理想氣體 5% 為標準：

| 溫度 | 理論的第二維里係數 | 偏離 5% 的密度 | 原因 |
| --- | --- | --- | --- |
| 0.8 | −1.66 | 約 0.04 | 吸引力讓壓力變小 |
| 1.4 | −0.025 | 約 0.17–0.18 | 接近波以耳溫度 1.42，吸引與排斥幾乎抵消 |
| 4.0 | +0.93 | 約 0.05 | 粒子體積讓壓力變大 |

- 撞牆量到的壓力（點）與維里定理算出的壓力（實線）在誤差範圍內一致。
- 低密度時，模擬結果貼近沒有任何可調參數的理論直線 $`1 + B_2\rho`$ （虛線）。
- 溫度 0.8 的曲線先降後升：密度低時吸引力重要，密度高時粒子體積重要。
- 限制：盒子有牆，靠牆的粒子少了一側的鄰居。密度高時這個影響比較明顯，增加粒子數可以減少它。

### cell list 的加速效果

![效能比較](figures/benchmark.png)

三種方法算出的力相同，差別只在速度：

- 純 Python 迴圈與 NumPy 全配對的時間都大約與 $N^2$ 成正比。NumPy 把迴圈交給編譯好的程式執行，快了好幾倍，但成長的趨勢不變。
- cell list 的時間與 $N$ 成正比。800 顆粒子時比 Python 迴圈快約 100 倍，3200 顆時比 NumPy 全配對快約 60 倍（實際倍數依電腦而定）。
- 粒子少於 200 顆時，建立格子的額外工作不划算，所以程式會自動改用全配對。

### 凡得瓦方程式

![凡得瓦方程式](figures/van_der_waals.png)

有了 cell list，可以用 1024 顆粒子量測，減少牆壁的影響。以溫度 0.8、1.4、4.0，密度 0.4 以下的數據擬合，得到 $a \approx 1.98$ 、 $b \approx 1.18$ （約化單位）。

- **準確度**：密度 0.4 以下，凡得瓦方程式的平均誤差約 2%，理想氣體則約 17%。
- **預測能力**：溫度 2.0 的數據沒有參與擬合，預測的最大誤差約 4%，理想氣體則約 33%。
- **臨界點**：由 $a$ 、 $b$ 推算 $T_c \approx 0.50$ 、 $\rho_c \approx 0.28$ 。文獻對相同位能的模擬結果是 0.459 與 0.35（[Smit & Frenkel, 1991](https://doi.org/10.1063/1.460477)）。這裡只用高溫氣體的數據，就能大致預測凝結發生的溫度。
- **限制**：密度超過 0.4 之後誤差快速變大。改變擬合的密度範圍（上限 0.2 到 0.5）， $b$ 會從 1.34 變到 1.12，可見 $a$ 、 $b$ 是有效參數，不是粒子固定不變的性質。

### 氣體凝結成液滴

![降溫動畫](figures/condensation.gif)

1000 顆粒子從溫度 1.0 慢慢降到 0.4。溫度降低後，粒子聚集成團，位能隨之下降。

![凝結](figures/condensation.png)

左邊是六個溫度下的粒子位置，藍色是凝結的粒子，橘色是氣體。右邊是凝結粒子的比例，每一點是 3 次模擬的平均。

- 溫度 1.0 時只有約 3% 的粒子聚在一起，溫度 0.4 時增加到約 70%，變化最快的地方在 0.40 到 0.475 之間。
- 一半粒子凝結的溫度約為 0.44–0.45，與文獻的臨界溫度 0.459 接近，也與前面用高溫氣體數據推算的 0.50 相差約 10%。兩個實驗用的是完全不同的數據，結果互相支持。
- 溫度 0.35 時，團塊內的粒子排成整齊的六角形，已經像晶體而不是液體。
- 限制：小團塊合併成大團塊很慢。維持更長的時間，低溫時的凝結比例還會再增加一些。

## 程式架構

### 執行流程

```
main.py 或 experiments/*.py
  └─ simulate()                         md/simulation.py
       ├─ initial_state()               格子點位置＋隨機方向的速度
       └─ 每個時間步重複：
            ├─ velocity_verlet_step()   md/integrator.py
            │    ├─ 移動粒子
            │    ├─ reflect_walls()     撞牆反彈，累積牆受到的衝量
            │    ├─ compute_forces()    md/forces.py
            │    │    └─ find_pairs()   粒子少用全配對，多則用 md/cell_list.py
            │    └─ 更新速度
            └─ rescale()                需要控制溫度時才執行（md/thermostat.py）
```

`simulate()` 會逐步產生 `Snapshot`（時間、位置、速度、動能、位能、牆受到的衝量）。動畫和所有實驗都從 `Snapshot` 計算物理量，所以量測的程式不會影響模擬本身。

### 主要函數與對應的理論

| 檔案 | 主要函數 | 如何實現理論 |
| --- | --- | --- |
| `md/config.py` | `Config` | 所有參數。採用約化單位，邊長由 $L = \sqrt{N/\rho}$ 算出（第 3 節） |
| `md/initialize.py` | `lattice_positions` | 把粒子排在格子點上，避免一開始就重疊 |
| | `random_velocities` | 速率幾乎相同、方向隨機，並讓總動量為零（第 6、8 節） |
| `md/forces.py` | `forces_from_pairs` | 計算 Lennard-Jones 力與位能，每對粒子只算一次，用牛頓第三定律套用到兩顆粒子（第 1、2 節） |
| | `pair_virial` | 計算維里，用來求壓力（第 6 節） |
| | `all_pairs` | 用 NumPy 一次算出所有粒子對的距離， $O(N^2)$ |
| `md/cell_list.py` | `cell_pairs` | 只檢查相鄰的格子， $O(N)$ （第 10 節） |
| `md/integrator.py` | `velocity_verlet_step` | 用 Velocity Verlet 前進一個時間步（第 4 節） |
| | `reflect_walls` | 彈性碰撞、碰撞時刻修正、累積衝量（第 5、6 節） |
| `md/thermostat.py` | `rescale` | 縮放速度，讓溫度等於目標（第 7 節） |
| | `linear_cooling` | 產生隨時間下降的目標溫度 |
| `md/measure.py` | `temperature` | 能量均分定理（第 6 節） |
| | `wall_pressure`、`virial_pressure` | 兩種壓力算法（第 6 節） |
| | `maxwell_boltzmann` | 理論速率分布，只用來和模擬比較（第 8 節） |
| | `is_condensed` | 由鄰居數判斷粒子是否凝結（第 12 節） |
| `md/simulation.py` | `simulate` | 把以上步驟串成模擬迴圈 |
| `md/visualize.py` | `animate` | 即時動畫與能量圖 |

### 實驗

| 檔案 | 驗證的理論 |
| --- | --- |
| `experiments/energy_check.py` | 能量守恆、Velocity Verlet 的精度（第 4、5、6 節） |
| `experiments/maxwell_boltzmann.py` | 速率分布（第 8 節） |
| `experiments/ideal_gas.py` | 理想氣體定律、第二維里係數 `second_virial`（第 6、7、9 節） |
| `experiments/benchmark.py` | cell list 的計算量（第 10 節） |
| `experiments/van_der_waals.py` | 以 `scipy.optimize.curve_fit` 擬合 $a$ 、 $b$ （第 11 節） |
| `experiments/condensation.py` | 凝結與臨界溫度（第 12 節） |

## 參考資料來源

**文獻**

1. J. E. Lennard-Jones, "Cohesion," *Proc. Phys. Soc.* **43**, 461 (1931). [doi:10.1088/0959-5309/43/5/301](https://doi.org/10.1088/0959-5309/43/5/301)：Lennard-Jones 位能
2. L. Verlet, "Computer 'Experiments' on Classical Fluids. I. Thermodynamical Properties of Lennard-Jones Molecules," *Phys. Rev.* **159**, 98 (1967). [doi:10.1103/PhysRev.159.98](https://doi.org/10.1103/PhysRev.159.98)：Verlet 積分
3. W. C. Swope, H. C. Andersen, P. H. Berens, K. R. Wilson, *J. Chem. Phys.* **76**, 637 (1982). [doi:10.1063/1.442716](https://doi.org/10.1063/1.442716)：Velocity Verlet 形式
4. B. Smit, D. Frenkel, "Vapor-liquid equilibria of the two-dimensional Lennard-Jones fluid(s)," *J. Chem. Phys.* **94**, 5663 (1991). [doi:10.1063/1.460477](https://doi.org/10.1063/1.460477)：用來比較的臨界溫度與密度
5. M. P. Allen, D. J. Tildesley, *Computer Simulation of Liquids*, 2nd ed., Oxford University Press (2017). [doi:10.1093/oso/9780198803195.001.0001](https://doi.org/10.1093/oso/9780198803195.001.0001)：分子動力學的標準教科書

第 4 項的數值直接用於本專題的比較，其他各項是所用方法的出處，供讀者查證。

**軟體**

- [NumPy](https://numpy.org/doc/stable/)、[SciPy](https://docs.scipy.org/doc/scipy/)、[Matplotlib](https://matplotlib.org/stable/)

**GitHub 程式**：沒有使用或修改現有的 GitHub 專案。

**AI 工具**：程式與文件由 Claude 協助撰寫，詳見 [AI_USAGE.md](AI_USAGE.md)。開發過程見 [DEVELOPMENT.md](DEVELOPMENT.md)。
