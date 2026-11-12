# 实测数据

本项目**不复制** SkyTEM 数据集（`MCWD3_dat.xyz` 约 10 MB），而是直接从
`segns-2024-tutorial` 仓库的数据目录读取。默认按**同级目录**查找：

```
<父目录>/
├── temSpectrum/                 ← 本项目
└── segns-2024-tutorial/
    └── data/
        ├── 20170606_337m2_Cal_DualWaveform_60Hz_414_412_418.gex
        └── MCWD3_dat.xyz
```

换机器、换目录时用环境变量覆盖：

```bat
set SKYTEM_DATA_DIR=D:\path\to\segns-2024-tutorial\data
```

或在命令行传 `--gex` / `--xyz`。

数据来源：SEG-NS 2024 SimPEG 教程（Salinas Valley, California；SkyTEM 系统；
MCWRA 资助，Aqua Geo Frameworks 采集/处理），
<https://github.com/simpeg/segns-2024-tutorial>。`.xyz` 已按发射电流和回线面积归一化，
`9999` 表示缺失值；`.gex` 给出 LM/HM 波形、测道中心、`RemoveInitialGates/NoGates`、
回线面积 337.04 m²、接收偏移 `(-13.25, 0, -2)` m 等。
