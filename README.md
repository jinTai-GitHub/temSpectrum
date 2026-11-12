# temspectrum

**从任意发射波形的瞬变电磁（TEM）时间域数据中提取系统频谱，并输出可反演的测区数据集。**

这个项目做四件事，可以自由拼接：

1. **构建正演算子**：把频率域响应 `B(f)` 映射为任意波形、任意测道时刻的时间域响应 `y(t)`；
2. **提取频谱与不确定度**：对数域高斯–牛顿反演恢复 `B(f)` 的实部/虚部，并由逆 Hessian
   按误差传播给出每个频点的 1σ 标准差；
3. **测区标准格式**：把单站结果组合成“信息文件 + 数据表”的 SkyTEM 风格测区数据集，
   可先插值到指定的 3–5 个 AEM 频点；
4. **octreeEM 导出**：把标准格式转成 octreeEM 的 `vfem-obs v2` AEM 观测表和可运行的
   `case.json` 模板。

项目是把原 `time2FreqTEM` 项目中真正有用的那一条链路
（`utils_dlfFWD.py` 的时频算子 + `utils_gaussNewton.py` 的 `gauss_newton_gx_adjoint3`
+ `utils_deConv260528.py` 的 `spectra_extract_gx_api3`）抽出来、去掉对比算法与绘图脚本后的
最小实现。算子的数值定义、DLF 系数、反演迭代策略都与原实现保持一致；原项目里的
MGDA/Fliege、SMW 求解、对数域正演、谱光滑与冲激响应光滑约束、协方差输出都保留。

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
std_re = result.std_real                             # 1σ of Re(B)
std_im = result.std_imag                             # 1σ of Im(B)
std_amp = result.amplitude_std                       # 1σ of |B|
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
res.std_real, res.std_imag, res.amplitude_std       # 1σ（见 §4）
res.branches["real"].predicted        # 每个测道的重建响应（缺失测道为 NaN）
res.branches["real"].relative_misfit  # 数据相对残差
res.branches["real"].relative_std     # 逐频点相对标准差
```

`relative_error` 在内部转成对数域权重 `1/(2*rel)`；`rms_tol=1` 表示“残差达到噪声水平”。
非有限或非正的测道数据/误差会被忽略（`NaN` 可以作为缺失测道直接传入）。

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

### 不确定度（误差传播）

`gauss_newton_multi` 在收敛点返回对数谱空间的逆 Hessian `C_x`（协方差）。令
`p = -B_part = exp(x)`，一阶误差传播（delta 方法）为

```
C_B = diag(p) C_x diag(p)
σ_B = sqrt(diag(C_B)) = |p| * sqrt(diag(C_x))
```

`extract_spectrum` 对实部/虚部分支各做一次，得到 `branch.std`（T/A）；`|B|` 的 1σ 再由

```
σ_|B| = sqrt( (Re(B)/|B| σ_Re)^2 + (Im(B)/|B| σ_Im)^2 )
```

给出（`SpectrumResult.amplitude_std`）。注意这是**正则化后的后验**标准差：数据项越弱、
参考先验越强，`σ` 越小；它不是纯数据反演的误差，也不包含参考模型本身的系统误差。
本次单站示例在 25 Hz 处 `σ/|B| ≈ 5–13%`，在 400–6400 Hz 处约 `1–3%`。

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
5. `extract_spectrum` 分别反演实部/虚部，并由逆 Hessian 传播得到每个频点的 1σ；
6. 输出 `spectrum.csv`（含 `std_real/std_imag/amplitude_std`）、`spectrum.npz`、
   `summary.json` 和一张 6 面板图（σ 数值在 `spectrum.csv`；图在本地
   `results/03_skytem_5590/` 生成，结果目录不入库）。

### 本次结果（station 206301 / 5590）

- 3 层参考模型：`152.1 / 7.4 / 3.8 Ω·m`，厚度 `15.4 / 55.5 m`（拟合 RMS 1.15）；
- 参与反演：20 个 LM + 27 个 HM 测道（各去掉 1 个 NaN）；
- 数据相对残差：LM `3.3%`（实部）/ `3.4%`（虚部），HM `2.6%`（实部/虚部几乎相同）；
  数据相对误差约 3%–7%，已到噪声水平；
- 提取谱与参考谱最大相对偏差 `1.7%`；
- 不确定度：25 Hz 处 `σ/|B| ≈ 13%`（实部）/ `5%`（虚部），400–6400 Hz 处约 `1–3%`；
- 输出：`results/03_skytem_5590/`。

![SkyTEM 实测频谱提取结果](docs/figures/skytem_spectrum_preview.png)

> 这个站的数据与 3 层模型高度一致，所以提取谱非常接近参考谱；这本身就是结果：
> 数据在噪声水平内支持该谱。若换一个差的参考（如均匀半空间），提取谱在数据约束的
> 低频/中频段仍能回到数据，但高频段会由光滑先验控制（可以把示例 02 的参考换成
> `ts.halfspace_spectrum(...)` 自行对比）。

---

## 6. 测区数据集：标准格式、采样与工作流

### 6.1 模块化流程

```
数据输入  →  频谱提取  →  频谱采样插值（可选）  →  标准输出  →  octreeEM 导出
```

| 阶段 | 模块 / 入口 | 说明 |
|---|---|---|
| 数据输入 | `temspectrum.skytem` / `temspectrum.dataset` | 读 `.gex` + `.xyz`；`load_skytem_survey` |
| 频谱提取 | `temspectrum.forward` + `temspectrum.extract` | `build_operator` / `extract_spectrum`（含 1σ） |
| 采样插值 | `temspectrum.sampling` | `resample_spectrum`（PCHIP，log f） |
| 标准输出 | `temspectrum.standard` | `write_standard` / `read_standard` |
| octreeEM | `temspectrum.octreeem` | `export_octreeem` |
| 一键流程 | `temspectrum.workflow` | `run_skytem_workflow(WorkflowConfig(...))` |

每个阶段都可以单独调用；`run_skytem_workflow` 只是把它们串起来的薄封装。

### 6.2 标准格式（两个文件）

仿照 SkyTEM 的“信息文件 + 数据表”：

**`spectrum_info.json`** —— 频点、参考谱、参考模型、采集几何、反演设置、列映射、QC：

```json
{
  "format": "temspectrum-standard-v1",
  "n_stations": 10609,
  "frequencies_hz": [25, 100, 400, 1600, 6400],
  "frequency_labels": ["01", "02", "03", "04", "05"],
  "base_columns": ["LINE_NO", "RECORD", "UTMX", "UTMY", "TIMESTAMP",
                   "ELEVATION", "ALT", "INVALT", "INVALTSTD"],
  "spectrum_columns": {
    "real": ["SPEC_DAT_RE_01", "SPEC_STD_RE_01", "..."],
    "imag": ["SPEC_DAT_IM_01", "SPEC_STD_IM_01", "..."]
  },
  "units": {"spectrum": "T/A (per unit current, single-turn equivalent)",
            "spectrum_std": "T/A (posterior 1-sigma)"},
  "reference": {"model": {...}, "height_m": 36.225,
                "frequency_hz": [...], "spectrum_real": [...], "spectrum_imag": [...]},
  "settings": {"lambda_factor": 100, "obj_weights": [1, 1],
               "acquisition": {"loop_area_m2": 337.04, "rx_offset_m": [-13.25, 0, -2]},
               "..." : "..."}
}
```

**`spectrum_data.csv`** —— 一行一个测点，基础列之后是实部块和虚部块：

```
LINE_NO,RECORD,UTMX,UTMY,TIMESTAMP,ELEVATION,ALT,INVALT,INVALTSTD,
SPEC_DAT_RE_01,SPEC_STD_RE_01,SPEC_DAT_RE_02,SPEC_STD_RE_02,...,SPEC_DAT_RE_05,SPEC_STD_RE_05,
SPEC_DAT_IM_01,SPEC_STD_IM_01,...,SPEC_DAT_IM_05,SPEC_STD_IM_05
```

每个频点一对 `SPEC_DAT` / `SPEC_STD`；缺失/失败测点写 `nan`。
另有 `spectrum_qc.csv`：`LINE_NO,RECORD,FLAG,N_LM,N_HM,RMS_REAL,RMS_IMAG,NOTE`
（`FLAG=0` 正常，`1` 有效测道不足，`2` 反演异常）。

### 6.3 频谱采样（可选）

全谱有 ~130 个 DLF 频点，但 AEM 三维反演通常只用几个频点。`resample_spectrum`
把复谱、标准差、参考谱一起插值到目标频率（默认在 `log10(f)` 上做 PCHIP）：

```python
sampled = ts.resample_spectrum(result, (100, 400, 1600))
sampled.real, sampled.imag, sampled.std_real, sampled.std_imag
```

默认频点：

```python
ts.DEFAULT_AEM_FREQUENCIES    # (25, 100, 400, 1600, 6400) Hz
ts.DEFAULT_AEM_FREQUENCIES_3  # (100, 400, 1600) Hz
```

目标频率必须在提取频段内；`extrapolate=True` 可外推，但外推段没有数据约束。

### 6.4 全测区结果（MCWD3，10 610 个测点）

```bash
python examples/04_survey_dataset.py
# 快速验证：--max-stations 200 --out results/_test
```

本次运行：

- 输入 10 610 行；1 行 `RECORD` 缺失被跳过，输出 **10 609** 个测点；
- 5 个频点：25 / 100 / 400 / 1600 / 6400 Hz；
- 全部 `FLAG=0`，用时约 **94 s**（参考模型缓存后重跑）；
- 输出：`results/survey/spectrum_info.json`、`spectrum_data.csv`（4.65 MB）、
  `spectrum_qc.csv`、`reference_model.json`、`workflow_summary.json`。

> 测区图保存在本地 `results/survey/survey_map_preview.png`（结果目录不入库；
> 运行示例 04 可重新生成）。

> 计算方式：**一个全测道算子**（LM 21 + HM 28）只建一次，所有测点共享；缺失测道用
> NaN 掩码在反演中剔除；参考谱用 3 层区域模型在测区中位飞行高度上算一次。
> `spectrum_info.json` 的 `reference.height_m` 是这个**评估高度**（36.225 m），
> `reference.model.height_m` 是参考模型在 5590 站拟合时的**拟合高度**（33.91 m）。

---

## 7. octreeEM 数据导出

```bash
# 单条测线 + 3 个频点，生成可运行的 case（默认 206301）
python examples/05_octreeem_export.py --validate

# 全部测点，只写观测表（不生成巨大的 case）
python examples/05_octreeem_export.py --all-stations --no-case

# 5 个频点、另一条线
python examples/05_octreeem_export.py --frequencies 25,100,400,1600,6400 --lines 100101
```

`export_octreeem` 输出：

| 文件 | 内容 |
|---|---|
| `octreeem_obs.txt` | `vfem-obs v2` AEM 表（18 列，场单位 A/m） |
| `case.json` | survey + 数据 + 半空间网格配方的最小可运行模板 |
| `export.json` | 局部坐标原点、频点、符号约定、路径 |

关键约定：

- 提取谱是 `B = μ0 H`（T/A）；octreeEM 的场是 `H`（A/m），所以
  `H = B / μ0`。
- AEM 数据表的列是 `srcKey srcX ... srcMom freq recKey recX ... re im`；
  `srcMom=1`，case 的 `moment = 337.04 A·m²`（1 A × 回线面积），
  这样单位电流的回线响应与提取谱一致。
- **虚部符号**：默认 `im = -H.imag`（与 octreeEM `cases/survey441` 的 AEM 基线相位一致）；
  若你的 case 用相反约定，加 `--no-conjugate`。
- 源在回线中心，接收点在 GEX 偏移处：`source - receiver = (13.25, 0, -2)` m（z 向下）。
- 坐标平移：`x,y` 减去测区最小 UTM，`z=-INVALT`（地面 z=0）；原点写在 `export.json`。

本次导出：

- `results/survey/octreeem_line206301/`：139 个测点 × 3 频点 = 417 行；
  `case.json` 已用 `mesh_backend --validate` 校验通过；
- `results/survey/octreeem_all/`：10 609 个测点 × 3 频点 = 31 827 行，只写观测表；
- 频点默认 100 / 400 / 1600 Hz；可用 `--frequencies` 选任意子集（3–5 个）。
  注意：`--frequencies` 必须是**标准数据集里已有的频点**（先在 `examples/04` 的
  `--frequencies` / `WorkflowConfig.frequencies` 里定义）；exporter 只做选择，不做二次插值。

> ⚠ octreeEM 当前的数据权重是**全局** `relativeNoise + floor`，不读取逐点 `SPEC_STD`；
> 逐点标准差保留在标准数据表中，后续可在 octreeEM 侧扩展逐行权重。
> 生成的 `case.json` 是**模板**：网格尺寸、IE 盒、正则化参数需要按实际测区和机器再调；
> 10 609 个源的 case 没有生成（太大），先用单线 case 跑通再扩测线。

---

## 8. 示例

| 脚本 | 内容 | 输出 |
|---|---|---|
| `examples/01_forward_operator.py` | 构建算子；层状模型谱 → 合成响应；实部/虚部一致性 | `results/01_forward_operator/` |
| `examples/02_synthetic_extraction.py` | 合成含噪数据 → 拟合参考 → 提取 → 与真值对比 | `results/02_synthetic_extraction/` |
| `examples/03_skytem_field_data.py` | SkyTEM 实测站频谱提取（σ 在 CSV） | `results/03_skytem_5590/` |
| `examples/04_survey_dataset.py` | 全测区 10 609 站 → 标准格式 + 测区图 | `results/survey/` |
| `examples/05_octreeem_export.py` | 标准格式 → octreeEM 观测表/case；选频点、选测线 | `results/survey/octreeem_*` |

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
- **不确定度**：协方差由逆 Hessian 按 delta 方法传播；噪声从 1% 加倍到 2% 时中位
  `σ` 约翻倍（测试 `test_std_scales_with_noise`）。单站实测在 25 Hz 处 `σ/|B| ≈ 5–13%`，
  400–6400 Hz 处约 `1–3%`；全谱中位数较大是因为包含了两端无数据约束的频点。
- **全测区**：10 610 行输入 → 10 609 站（1 行缺 `RECORD` 跳过），5 频点，全部
  `FLAG=0`，约 94 s；标准数据 4.65 MB。
- **octreeEM**：单线 139 站 × 3 频点 = 417 行，`case.json` 通过
  `mesh_backend --validate`；全部测点观测表 31 827 行。
- **实测**：见上一节。

---

## 9. API 一览

```python
# --- 正演与单站提取 ---------------------------------------------------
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

temspectrum.extract_spectrum(operator, observed, reference, *,
                             relative_error=0.03, ...)
temspectrum.SpectrumResult
# frequency, real, imag, complex, amplitude, phase,
# std_real, std_imag, amplitude_std, branches

# --- 采样 / 标准格式 ---------------------------------------------------
temspectrum.resample_spectrum(result, frequencies, method="pchip")
temspectrum.SampledSpectrum
temspectrum.DEFAULT_AEM_FREQUENCIES    # 5 频点
temspectrum.DEFAULT_AEM_FREQUENCIES_3  # 3 频点

temspectrum.StandardDataset / StationSpectrum
temspectrum.write_standard(dataset, info_path, data_path, qc_path=...)
temspectrum.read_standard(info_path, data_path)

# --- 测区 / 工作流 -----------------------------------------------------
temspectrum.load_skytem_survey(gex, xyz)
temspectrum.build_full_operator(survey)
temspectrum.fit_station_reference(survey, line, record, n_layers=3)
temspectrum.reference_from_model(operator, model, height=...)
temspectrum.extract_station(operator, survey, row, reference, frequencies, ...)
temspectrum.extract_survey(survey, operator, reference, frequencies, ...)
temspectrum.WorkflowConfig(...)
temspectrum.run_skytem_workflow(config)

# --- 参考谱 / octreeEM -------------------------------------------------
temspectrum.LoopModel(resistivity, depth, height, radius, n_turns=1.0,
                      rx_offset=(0,0,0))
temspectrum.loop_spectrum(frequencies, model)          # empymod, 二次场 B=mu0*H
temspectrum.halfspace_spectrum(frequencies, rho, height=..., radius=...)
temspectrum.fit_layered_model(operator, data, relative_error, n_layers=3, ...)
temspectrum.export_octreeem(dataset, out_dir, frequencies=..., lines=..., ...)
temspectrum.skytem.parse_gex / read_xyz / select_station /
    station_measurements / make_channels
```

---

## 10. 目录

```
temSpectrum/
├── temspectrum/
│   ├── dlf.py          # DLF 网格、频率->冲激响应矩阵、Lagrange 插值、波形卷积
│   ├── waveform.py     # 分段线性波形与标准波形
│   ├── forward.py      # Channel / ForwardOperator / build_operator
│   ├── inversion.py    # 对数域 Gauss-Newton + MGDA/Fliege + SMW + 线搜索
│   ├── extract.py      # extract_spectrum（谱 + 1σ）/ SpectrumResult
│   ├── reference.py    # empymod 1D 参考谱（可选）
│   ├── fit.py          # 少量层拟合参考模型（可选）
│   ├── skytem.py       # SkyTEM .gex/.xyz 读取
│   ├── sampling.py     # 频谱重采样（复谱 + 标准差 + 参考谱）
│   ├── standard.py     # 标准格式：信息 JSON + 数据 CSV + QC
│   ├── dataset.py      # 全测区：共享算子、参考谱、逐站提取
│   ├── octreeem.py     # vfem-obs AEM 表 + case.json 模板
│   ├── workflow.py     # 一键流程（输入→提取→采样→标准→octreeEM）
│   └── data/key81_2009.npz  # 81 点 Key 2009 DLF 系数
├── examples/           # 01–05
├── tests/              # 13 个测试
├── docs/figures/       # README 预览图
└── results/            # 本地生成（.gitignore）
```

---

## 11. 局限与注意事项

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
6. **后验不确定度**：`std` 是“数据 + 光滑正则化”后的后验 1σ，不是纯数据误差；参考模型的
   系统误差不在其中。弱约束频段（两端）的 `σ/|B|` 会明显变大。
7. **octreeEM 虚部符号**：`export_octreeem` 默认 `im = -H.imag`，依据是
   `cases/survey441` 的 AEM 基线相位；换参考或换正演约定时先用一个小 case 验证再跑大反演。
8. **octreeEM 权重**：当前 `dataWeights` 是全局 `relativeNoise + floor`，逐点 `SPEC_STD`
   还没有接入；标准数据表保留了逐点标准差，方便以后扩展。
9. **case.json 是模板**：网格根盒/加密等级、IE 盒、正则化、迭代数都按测区规模再调；
   10 609 个源的 case 没有生成，先用单线 case 跑通再扩线。
10. **测点数**：MCWD3 原始 10 610 行中有 1 行 `RECORD` 缺失，标准数据集输出 10 609 站；
   `workflow_summary.json` 记录了 `n_input_stations` 与 `n_skipped_missing_metadata`。

---

## 12. 数据与致谢

- 原始算法与 DLF 时频算子：`time2FreqTEM`（李金泰），本项目的数值定义以其为准；
- 实测数据：SEG-NS 2024 SimPEG 教程（Salinas Valley SkyTEM，MCWRA / Aqua Geo Frameworks），
  <https://github.com/simpeg/segns-2024-tutorial>；
- 1D 电磁正演：`empymod`（emsig）；
- DLF 系数：Key (2012) 的 81 点滤波器（`empymod.filters.Fourier().key_81_2009`）。
