# temspectrum

**从任意发射波形的瞬变电磁（TEM）时间域数据中提取系统频谱。**

这个项目只保留两件事：

1. **构建正演算子**：把频率域响应 `B(f)` 映射为任意波形、任意测道时刻的时间域响应 `y(t)`；
2. **提取频谱**：给定实测/合成的 `y(t)` 与波形、测道时刻，用对数域高斯–牛顿反演恢复 `B(f)` 的实部与虚部。

项目是把原 `time2FreqTEM` 项目中真正有用的那一条链路
（`utils_dlfFWD.py` 的时频算子 + `utils_gaussNewton.py` 的 `gauss_newton_gx_adjoint3`
+ `utils_deConv260528.py` 的 `spectra_extract_gx_api3`）抽出来、去掉对比算法与绘图脚本后的
最小实现。算子的数值定义、DLF 系数、反演迭代策略都与原实现保持一致；原项目里的
MGDA/Fliege、SMW 求解、对数域正演、谱光滑与冲激响应光滑约束都保留。

---

## 1. 安装

只做算子构建和反演，只需要 `numpy` 和 `scipy`：

```bash
pip install -e .
```

跑示例（需要 `empymod` 生成参考谱、`pandas` 读 `.xyz`、`matplotlib` + `scienceplots` 出图）：

```bash
pip install -e ".[examples]"
```

> 在这台机器上，`empymod` 首次 import 会触发 numba 的 JIT 编译，可能非常慢（数分钟）。
> 示例脚本在 import `empymod` 之前都设置了 `NUMBA_DISABLE_JIT=1`；自己写脚本时也建议在
> 文件最顶部加一行 `os.environ.setdefault("NUMBA_DISABLE_JIT", "1")`。

---

## 2. 两分钟上手

```python
import os
os.environ.setdefault("NUMBA_DISABLE_JIT", "1")   # 用 empymod 时建议设置

import numpy as np
import temspectrum as ts

# ---- 1) 观测系统：波形 + 测道时刻 ----
channels = [
    ts.Channel("LM", np.logspace(-5, -3, 21),
               ts.triangle(-1.5e-3, -1.0e-3, -1e-10, 1.0)),
    ts.Channel("HM", np.logspace(-4, -2, 25),
               ts.trapezoid([-4e-3, -2e-3], [-0.3e-3, -1e-10], 1.0)),
]

# ---- 2) 正演算子 ----
op = ts.build_operator(channels)
print(op)   # ForwardOperator(channels=[LM:21, HM:25], n_freq=..., ...)

# ---- 3) 一个已知地电模型 -> 参考频谱 -> 合成数据 ----
model = ts.LoopModel(
    resistivity=[1e20, 120.0, 8.0, 60.0],   # 空气 + 3 层
    depth=[0.0, 60.0, 160.0],
    height=35.0, radius=12.0,
)
B = ts.loop_spectrum(op.frequencies, model)          # 复频谱 (T/A)
y = op.synthesize("real", B.real)                    # 用实部/余弦表示合成
# 也可以 op.synthesize("imag", B.imag)，两者对因果谱完全一致

# ---- 4) 从数据提取频谱 ----
result = ts.extract_spectrum(
    op, y, B,                                        # 实测时把 B 换成参考谱
    relative_error=0.02,
    obj_weights=[1, 1],                              # LM/HM 等权；None 为 MGDA
    lambda_factor=1e2,
)
print(result.summary())
B_ext = result.complex                               # = real + i*imag
freq  = result.frequency
```

### 正演：`synthesize`

```python
y_real = op.synthesize("real", B.real)   # 实部/余弦表示
y_imag = op.synthesize("imag", B.imag)   # 虚部/正弦表示
```

对物理（因果）频谱，二者给出同一个时间域响应；示例 01 会把最大相对差打印出来
（典型值 `1e-6` 量级）。**它们不是相加关系**：实部和虚部是同一实信号的两个等价表示，
分别对应反演中的两个独立子问题。

### 反演：`extract_spectrum`

```python
res = ts.extract_spectrum(
    op, [y_lm, y_hm], B_ref,
    relative_error=[rel_lm, rel_hm],   # 标量或逐测道数组
    obj_weights=None,                  # None=MGDA, [1,1]=固定等权, 0/1=只用某一道
    mgda_norm="raw", mgda_weight_mode="alpha",
    mo_solver="mgda",                  # 或 "fliege"
    lambda_factor=1e3, max_iter=1000, rms_tol=1.0,
)
res.real, res.imag, res.amplitude, res.phase
res.branches["real"].predicted        # 每个测道的重建响应
res.branches["real"].relative_misfit  # 数据相对残差
```

`relative_error` 在内部转成对数域权重 `1/(2*rel)`；`rms_tol=1` 表示“残差达到噪声水平”。

---

## 3. 正演算子的数学结构

对每个测道（一个波形 + 一组测道时刻），离散正演为

```
y = C @ L @ D @ b
```

其中：

| 符号 | 代码 | 含义 |
|---|---|---|
| `b` | `op.frequencies` 上的 `B.real` 或 `B.imag` | 频率域响应（复频谱的一部分） |
| `D` | `op.impulse_cos` / `op.impulse_sin` | DLF 把频率域响应变成对数时间网格上的冲激响应 |
| `L` | `op.interpolation` | 从 DLF 的扩展时间网格插值到所需时间网格（5 阶 Lagrange） |
| `C` | `convolution_matrix(...)` | 波形分段线性、Gauss–Legendre 积分的时间域卷积 |
| `y` | `op.synthesize(...)` | 测道时刻的全波形响应 |

最终每个测道存两个矩阵：

```python
A_real = op.matrix(channel, "real")   # y = A_real @ B.real
A_imag = op.matrix(channel, "imag")   # y = A_imag @ B.imag
```

`A_imag` 已经包含原实现中 `-dlfMat_sin` 的负号，因此两个分支的物理符号约定是统一的：
对本文的 `B = mu0*H`（`exp(+i omega t)`、z 向下、二次场），导电大地在感兴趣频段内
`Re(B) < 0`、`Im(B) < 0`，对应的正演响应为正的衰减 `dBz/dt`。

**参考谱的作用**：反演在 `p = -B > 0` 的对数域进行，初始模型与正则化中心都取自参考谱
（通常是一个背景/层状模型的 `B_ref`）。它决定低频外推和符号约定；数据项决定
数据能约束的频段。`temspectrum.reference` 用 `empymod` 计算水平回线在 1D 层状大地上的
二次场，`temspectrum.fit.fit_layered_model` 可以先用少量层拟合测道、再把该模型的谱当参考。

---

## 4. 反演的数值细节

对每个分支（实部 / 虚部）独立求解

```
phi(x) = 1/2 sum_j alpha_j || w_j (log((A_j p)^2) - log(y_j^2)) ||^2
       + 1/2 lambda_x || Dx (x - x_ref) ||^2
       + 1/2 lambda_gx || Dg (g(x) - g_ref) ||^2
```

- `x = log(p)`, `p = -Re(B)` 或 `-Im(B)`，天然保证正性；
- `Dx` 是 `log(f)` 上的一阶差分（频谱光滑）；
- `g(x) = log((D p)^2)` 是冲激响应，`Dg` 是 `log(t)` 上的二阶差分（响应光滑）；
- 两个数据源（LM/HM）用 **MGDA** 最小范数点融合，或固定权重/单数据源；
- 线性系统用 **SMW（Sherman–Morrison–Woodbury）** 求解，不显式构造/求逆模型空间 Hessian；
- 强 Wolfe 线搜索、正则化参数自适应、协方差输出，均沿用原实现。

原实现的全部选项都在 `extract_spectrum` 中保留：`obj_weights`、`rms_stop`、
`mgda_norm`、`mgda_weight_mode`、`mo_solver`（`mgda` / `fliege`）、`fliege_beta`。

> 经验：`mgda_norm="raw"` 在两道梯度量级差很多时可能把权重压到单道（`alpha -> 0/1`），
> 表现为另一道不被拟合。此时用 `obj_weights=[1, 1]` 或 `mgda_norm="unit"`。示例 03 默认
> 用固定等权；示例 02 也可以改 `--mgda` 对比。

---

## 5. 实测数据：SkyTEM（Salinas Valley）

数据来自 SEG-NS 2024 教程仓库（`segns-2024-tutorial`）：

```
data/20170606_337m2_Cal_DualWaveform_60Hz_414_412_418.gex   # 波形、测道、几何
data/MCWD3_dat.xyz                                         # 逐站数据
```

教程里的使用方式是：`n_lm_gates = NoGates - RemoveInitialGates`（21），
`n_hm_gates`（28）；测道时刻 `= gate_centers[first:last] + GateTimeShift + MeaTimeDelay`；
数据文件已按发射电流和回线面积归一化，乘以面积即得到“单位峰值电流、单匝”的 `dBz/dt`（T/s）。
本项目把这套读取封装在 `temspectrum.skytem` 中。

### 运行

```bash
# 默认：line 206301, record 5590（教程里用的那个站）
python examples/03_skytem_field_data.py

# 换站 / 重新拟合参考模型
python examples/03_skytem_field_data.py --line 206301 --record 5590 --refit
```

数据目录默认按同级目录 `..\segns-2024-tutorial\data` 查找（本项目与 `segns-2024-tutorial`
放在同一个父目录下即可），也可用环境变量或命令行覆盖：

```bash
set SKYTEM_DATA_DIR=D:\path\to\segns-2024-tutorial\data
python examples/03_skytem_field_data.py --gex ... --xyz ...
```

### 处理流程

1. 解析 `.gex`，取 LM/HM 波形、测道中心、`RemoveInitialGates:NoGates`、面积、匝数、接收偏移；
2. 读 `.xyz`，取该站 LM/HM 数据与相对误差，去掉 `9999` 和 NaN；
3. 由波形 + 有效测道构建 `ForwardOperator`；
4. 用 3 层模型拟合测道（`fit_layered_model`），得到参考谱 `B_ref`（结果缓存在
   `results/03_skytem_5590/reference_model.json`）；
5. `extract_spectrum` 分别反演实部/虚部；
6. 输出 `spectrum.csv`、`spectrum.npz`、`summary.json` 和一张 6 面板图。

### 本次结果（station 206301 / 5590）

- 3 层参考模型：`152.1 / 7.4 / 3.8 Ω·m`，厚度 `15.4 / 55.5 m`（拟合 RMS 1.15）；
- 参与反演：20 个 LM + 27 个 HM 测道（各去掉 1 个 NaN）；
- 数据相对残差：LM `3.3%`（实部）/ `3.4%`（虚部），HM `2.6%`（实部/虚部几乎相同）；
  数据相对误差约 3%–7%，已到噪声水平；
- 提取谱与参考谱最大相对偏差 `1.7%`；
- 输出：`results/03_skytem_5590/`。

![SkyTEM 实测频谱提取结果](docs/figures/skytem_spectrum_preview.png)

> 这个站的数据与 3 层模型高度一致，所以提取谱非常接近参考谱；这本身就是结果：
> 数据在噪声水平内支持该谱。若换一个差的参考（如均匀半空间），提取谱在数据约束的
> 低频/中频段仍能回到数据，但高频段会由光滑先验控制（可以把示例 02 的参考换成
> `ts.halfspace_spectrum(...)` 自行对比）。

---

## 6. 示例

| 脚本 | 内容 | 输出 |
|---|---|---|
| `examples/01_forward_operator.py` | 构建算子；层状模型谱 → 合成响应；实部/虚部一致性 | `results/01_forward_operator/` |
| `examples/02_synthetic_extraction.py` | 合成含噪数据 → 拟合参考 → 提取 → 与真值对比 | `results/02_synthetic_extraction/` |
| `examples/03_skytem_field_data.py` | SkyTEM 实测站频谱提取 | `results/03_skytem_5590/` |

图件按论文风格保存：`PNG 1200 dpi + PDF + 150 dpi preview`，透明底、Times New Roman、
scienceplots。

![合成反演验证（2% 噪声，参考为拟合 3 层模型）](docs/figures/synthetic_extraction_preview.png)

### 验证结果

- **算子一致性**：对同一因果谱，`A_real @ B.real` 与 `A_imag @ B.imag` 的最大相对差
  在示例 01 中为 `5.6e-7`（LM）和 `8.0e-6`（HM）。
- **合成反演**：参考谱取真值时，恢复谱误差 `~1e-4`；参考谱取“拟合 3 层模型”时，
  2% 噪声下 `2–20 kHz` 内复谱误差中位数 `2.6%`、90 分位 `10.5%`，数据残差 `~1.5%`。
- **与原实现交叉验证**：对同一合成数据、同一参考（30 Ω·m 半空间）、同一
  `obj_weights=[1, 1]`，新实现与原 `spectra_extract_gx_api3` 恢复的复谱中位相对差
  `0.52%`、90 分位 `1.06%`；两者相对真值的偏差也一致（都受同一个参考先验影响），
  说明差异只是网格/插值的毫厘。
- **实测**：见上一节。

---

## 7. API 一览

```python
temspectrum.build_operator(channels, dlf=None, interp_order=5, n_quad=3)
temspectrum.Channel(name, times, waveform)
temspectrum.Waveform(time, amplitude)
temspectrum.step_off(...), trapezoid(...), triangle(...), half_sine(...)

operator.frequencies, operator.step_times
operator.matrix(channel, "real"|"imag")
operator.step_matrix("real"|"imag")
operator.impulse_response(part, spectrum_part)
operator.synthesize(part, spectrum_part, channel=None)
operator.synthesize_complex(spectrum, channel=None)

temspectrum.extract_spectrum(operator, observed, reference, *, relative_error=0.03, ...)
temspectrum.SpectrumResult   # frequency, real, imag, complex, amplitude, phase, branches

temspectrum.LoopModel(resistivity, depth, height, radius, n_turns=1.0, rx_offset=(0,0,0))
temspectrum.loop_spectrum(frequencies, model)          # empymod, 二次场 B=mu0*H
temspectrum.halfspace_spectrum(frequencies, rho, height=..., radius=...)
temspectrum.fit.fit_layered_model(operator, data, relative_error, n_layers=3, ...)
temspectrum.skytem.parse_gex / read_xyz / select_station / station_measurements / make_channels
```

---

## 8. 目录

```
temSpectrum/
├── temspectrum/
│   ├── dlf.py          # DLF 网格、频率->冲激响应矩阵、Lagrange 插值、波形卷积
│   ├── waveform.py     # 分段线性波形与标准波形
│   ├── forward.py      # Channel / ForwardOperator / build_operator
│   ├── inversion.py    # 对数域 Gauss-Newton + MGDA/Fliege + SMW + 线搜索
│   ├── extract.py      # extract_spectrum / SpectrumResult
│   ├── reference.py    # empymod 1D 参考谱（可选）
│   ├── fit.py          # 少量层拟合参考模型（可选）
│   ├── skytem.py       # SkyTEM .gex/.xyz 读取
│   └── data/key81_2009.npz  # 81 点 Key 2009 DLF 系数
├── examples/
├── tests/
└── results/
```

---

## 9. 局限与注意事项

1. **谱的非唯一性**：测道数（~50）远少于频率点数（~130），高频/低频边缘由光滑先验和
   参考谱控制。提取谱应理解为“在给定参考与光滑约束下、与数据一致的一条谱”，
   不是逐频点唯一解。换参考会改变数据约束较弱的频段。
2. **参考谱的符号约定**：`p_ref = -B_ref` 必须为正；本项目约定 `B = mu0*H`、
   `exp(+i omega t)`、z 向下、二次场。若你的数据符号相反，把数据与参考谱同时乘 `-1`。
3. **几何近似**：正演算子本身与几何无关（只依赖波形和测道时刻）；`reference.loop_spectrum`
   用“等效面积圆回线 + 边缘电偶极子”近似，仅用于参考谱。精确的六边形回线/接收偏移
   可以用 SimPEG 或 empymod 的其他布置替换参考谱。
4. **数据归一化**：SkyTEM `.xyz` 已按电流和面积归一化；本项目按 `data * area` 还原为
   “单位峰值电流、单匝”响应，`n_turns=1`。若处理其他系统，请确认数据是否按匝数归一化。
5. **`mgda_norm="raw"` 的退化**：见 §4 的经验说明。

---

## 10. 数据与致谢

- 原始算法与 DLF 时频算子：`time2FreqTEM`（李金泰），本项目的数值定义以其为准；
- 实测数据：SEG-NS 2024 SimPEG 教程（Salinas Valley SkyTEM，MCWRA / Aqua Geo Frameworks），
  <https://github.com/simpeg/segns-2024-tutorial>；
- 1D 电磁正演：`empymod`（emsig）；
- DLF 系数：Key (2012) 的 81 点滤波器（`empymod.filters.Fourier().key_81_2009`）。
