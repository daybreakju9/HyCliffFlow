# HyCliffFlow: Hyperbolic Flow-Guided Molecular Representation Learning for Activity Cliff Prediction

HyCliffFlow 结合分子的二维拓扑和三维几何信息预测活性悬崖，可使用双曲空间中的黎曼流匹配作为辅助监督。代码支持匹配分子对（MMP）和公共核心与取代基（SUB）两种建模方式。

[English](README.md)

## 快速启动

在仓库根目录执行：

```bash
conda env create -f requirements.yml
conda activate HyCliffFlow

# 解压构象缓存
python -m zipfile -e data/3d_cache/rdkit_etkdg_v1.zip data/3d_cache/rdkit_etkdg_v1

# MMP：关闭流匹配
python main.py --model mmp --random_seed 42

# SUB：启用 RCFM
python main.py --model sub --transport-mode rcfm --FM_lamda 0.5 --random_seed 42
```

`main.py` 默认依次运行 Thrombin、MOR、MC4R 三个靶点；命令行的 `--target_name` 会被该列表覆盖。模型权重保存在 `result/`，不随仓库提供。

## 项目结构

```text
HyCliffFlow/
├── args.py                     # 参数配置
├── main.py                     # 训练与评估入口
├── requirements.yml            # Conda 环境
├── data/
│   ├── *_mmps.csv               # 三个靶点的分子对数据
│   └── 3d_cache/rdkit_etkdg_v1.zip
├── model/
│   ├── mmp.py                  # 完整分子对模型
│   └── sub.py                  # 公共核心与取代基模型
├── utils/                      # 数据加载、几何编码、流匹配、训练和划分工具
└── baseline/
    ├── ACGCN/
    ├── DGNN-DDI/
    ├── ECFP-MLP/
    ├── GRU/
    ├── LSTM/
    ├── MPNN/
    ├── PaiNN/
    └── retrain_inputs/          # 基线固定数据、五折划分和校验清单
```

基线使用各自入口：ACGCN、DGNN-DDI 为 `main.py`，ECFP-MLP、GRU、LSTM 为 `run_acnet.py`，MPNN 为 `run_baseline.py`，PaiNN 为 `run_painn.py`。PaiNN 支持 MMP 和 SUB。具体选项查看对应入口的 `--help`。

仓库保留源码、默认配置、固定输入和构象缓存 ZIP；权重、日志、实验结果及生成的指纹/特征缓存不纳入 Git。

## 常用参数

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `--model` | `mmp` | 模型分支：完整分子对 `mmp` 或核心/取代基 `sub` |
| `--representation-mode` | `fused` | 二维三维融合 `fused`、仅二维 `pure2d`、仅三维 `pure3d` |
| `--geometry_encoder` | `legacy` | 三维编码器：`legacy` 或 `gcp_complete` |
| `--transport-mode` | `none` | 关闭 `none`、双曲残差 `residual`、双曲流匹配 `rcfm`、欧氏流匹配 `abp` |
| `--FM_lamda` | `0.0` | BCE 与运输损失的混合权重，范围 `[0, 1]` |
| `--random_seed` | 随机整数 | 数据划分及训练随机种子，复现时显式指定 |
| `--device` | 有 CUDA 时为 `cuda:0`，否则 `cpu` | 运行设备 |
| `--batch_size` | `64` | Batch 大小 |
| `--learning_rate` | `0.001` | 学习率 |
| `--early_stopping_patience` | `25` | 验证指标未改善时的早停耐心轮数 |
| `--split_mode` | `fivefold` | 五折 `fivefold` 或化合物留出 `axv` |
| `--validation_fraction` | `0.2` | 五折中剩余数据用于验证的比例 |
| `--threshold_objective` | `BA` | 验证阈值选择目标：`BA`、`F1`、`MCC` |
| `--export_splits` | 关闭 | 导出实际五折清单到 `--split_output_dir`（默认 `./splits`） |
| `--conformer_cache_dir` | `./data/3d_cache` | 构象缓存根目录 |
| `--rebuild_conformer_cache` | 关闭 | 重新生成构象缓存 |
| `--result_dir` | `./result` | 权重输出根目录 |
| `--experiment_name` | `optimized` | 区分实验的输出子目录名 |

`pure2d` 和 `pure3d` 要求 `--transport-mode none --FM_lamda 0`。完整参数查看 `python main.py --help`。
