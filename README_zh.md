# HyCliffFlow: Pairwise 2D–3D Molecular Representation Learning via Hyperbolic Residual Conditional Flow Matching for Activity Cliff Prediction

[English](README.md)

HyCliffFlow 是一个用于成对活性悬崖预测的研究实现。项目结合二维分子图学习、三维相对几何消息传递和可选的表征空间流匹配，并提供两种模型：

- **MMP**：对两个完整分子分别进行二维和三维编码。
- **SUB**：对公共核心进行二维编码，对两个取代基进行二维—三维融合编码。

主任务是活性悬崖二分类。项目还支持欧氏流匹配（FM）、双曲残差条件流匹配（HRCFM），以及对应的欧式消融版本（ABP）作为辅助目标。

## 项目特点

- 面向活性悬崖预测的成对二维—三维表征学习。
- 支持完整分子对和公共核心/取代基两种模型。
- 使用 DGL-LifeSci GCN 学习二维拓扑。
- 使用相对位移和距离进行三维几何消息传递。
- 支持 Euclidean FM、HRCFM 和 ABP。
- 使用确定性 RDKit 构象生成和持久化缓存。
- 支持分层五折与重复 AXV 评估。
- 内置三个靶点的分子对数据集。

## 模型架构

```mermaid
flowchart LR
    G["二维分子图"] --> E2["二维 GCN 编码器"]
    C["三维坐标"] --> E3["三维几何编码器"]
    E2 --> Z2["z2d"]
    E3 --> Z3["z3d"]
    Z2 --> F["二维—三维融合"]
    Z3 --> F
    F --> P["分子对表征"]
    P --> Y["活性悬崖概率"]
    Z2 --> FM["可选 FM / HRCFM / ABP"]
    Z3 --> FM
```

### 二维编码器

二维分支使用 DGL-LifeSci GCN 和加权求和/最大值图读出。每个原子由 32 维特征表示，包括元素类型、度、隐式化合价、杂化类型和芳香性。

### 三维编码器

逐层公式、维度、参数量与实现细节见 [3Dencoder.md](docs/3Dencoder.md)。

主模型与默认配置使用 `legacy`：两层沿键边传播的残差几何编码器，MMP 输出 256 维、SUB 输出 64 维。新版通过 `--geometry_encoder gcp_complete` 显式启用，作为对照保留，需使用对应训练权重。设计动机是让浅层局部几何与 SUB 的核心—取代基分解服务于微小结构差异；“完备几何看不见取代差异”尚未得到匹配消融支持。

对于每条有向键 `i -> j`，三维编码器构造：

```text
concat(h_i, h_j, ||p_j - p_i||, p_j - p_i)
```

边 MLP 生成消息，目标节点对收到的消息求和，节点 MLP 以残差形式更新表征。门控求和池化和最大池化共同产生图级 `z3d`。

编码器使用相对坐标，因此不依赖全局平移。由于相对位移的笛卡尔分量直接进入普通 MLP，本实现不宣称严格旋转不变性或 SE(3) 等变性。

### 二维—三维融合

```text
u = FusionMLP(concat(z2d, z3d))
```

融合后的分子对表征进入 sigmoid 二分类器。

## 模型分支

### MMP：`HyCliffFlowMMP`

实现在 [`model/mmp.py`](model/mmp.py)。

两个完整分子分别进行编码：

```text
分子 1 -> z2d_1 + z3d_1 -> u1
分子 2 -> z2d_2 + z3d_2 -> u2

pair = concat(u1, u2, u1 - u2, abs(u1 - u2))
```

| 组件 | 维度 |
| --- | --- |
| 二维 GCN | 32 -> 128 -> 256 -> 512 |
| 二维图级表征 | 256 |
| 三维图级表征 | 256 |
| 融合分子表征 | 256 |
| 分类器 | 1024 -> 1 |

### SUB：`HyCliffFlowSUB`

实现在 [`model/sub.py`](model/sub.py)。

公共核心只使用二维编码器，两个取代基同时使用二维和三维编码器：

```text
公共核心 -> core_2d
取代基 1 -> sub1_2d + sub1_3d -> sub1
取代基 2 -> sub2_2d + sub2_3d -> sub2

pair = concat(core_2d, sub1, sub2, sub1 - sub2, abs(sub1 - sub2))
```

| 组件 | 维度 |
| --- | --- |
| 核心 GCN | 32 -> 256 -> 512 -> 1024 |
| 核心表征 | 256 |
| 取代基 GCN | 32 -> 64 -> 128 -> 256 |
| 取代基二维/三维表征 | 64 |
| 融合取代基表征 | 64 |
| 分类器 | 512 -> 1024 -> 1 |

由于公共核心不使用三维目标，流匹配损失只在两个取代基上计算。

## 流匹配辅助目标

实现在 [`utils/flow_matching.py`](utils/flow_matching.py)。停止梯度后的三维图级表征作为目标，二维表征作为条件：

```text
condition = z2d
target = stopgrad(z3d)
```

| 模式 | 参数 | 说明 |
| --- | --- | --- |
| HRCFM | `--transport-mode residual` | Poincare ball 测地线插值；学习从当前位置指向目标的残差切向速度 |
| ABP | `--transport-mode abp` | 当前新训练版本是匹配双曲分支噪声尺度的标准欧氏流匹配，目标速度为 `x1 - x0`；加载旧版检查点时保留旧目标 `x1 - xt` |

训练总目标为：

```text
L_total = L_weighted_BCE + FM_LAMDA * L_aux
```

`--transport-mode` 可选 `none`（默认）、`residual`、`rcfm`、`abp`。

## 项目结构

```text
.
├── .gitignore
├── README.md
├── README_zh.md
├── args.py
├── main.py
├── requirements.yml
├── data/
│   ├── thrombin_mmps.csv
│   ├── mu_opioid_receptor_mmps.csv
│   └── melanocortin_receptor_4_mmps.csv
├── model/
│   ├── mmp.py
│   └── sub.py
└── utils/
    ├── data_loader.py
    ├── flow_matching.py
    ├── GCNPredictor.py
    ├── Geometriclearning_utils.py
    ├── geometry.py
    ├── model_utils.py
    ├── train.py
    └── util.py
```

| 路径 | 职责 |
| --- | --- |
| [`args.py`](args.py) | 命令行参数和运行配置 |
| [`main.py`](main.py) | 构象预处理、数据划分、训练和评估 |
| [`model/mmp.py`](model/mmp.py) | 完整分子对模型 |
| [`model/sub.py`](model/sub.py) | 公共核心/取代基模型 |
| [`utils/data_loader.py`](utils/data_loader.py) | 分子对增强、图准备和分批 |
| [`utils/flow_matching.py`](utils/flow_matching.py) | FM、HRCFM、ABP 和 Poincare ball 运算 |
| [`utils/GCNPredictor.py`](utils/GCNPredictor.py) | 二维 GCN 封装和图读出 |
| [`utils/Geometriclearning_utils.py`](utils/Geometriclearning_utils.py) | 三维几何编码器 |
| [`utils/geometry.py`](utils/geometry.py) | RDKit 构象生成和缓存读写 |
| [`utils/model_utils.py`](utils/model_utils.py) | 原子/键特征和 DGL 图构建 |
| [`utils/train.py`](utils/train.py) | 优化、验证、模型保存和早停 |
| [`utils/util.py`](utils/util.py) | 加权 BCE、评估指标和 batch 执行 |

运行时生成的 `logs/`、`data/3d_cache/` 和 Python 缓存文件已由 [`.gitignore`](.gitignore) 排除。

## 环境安装

仓库提供的 Conda 环境面向 Linux x86-64、Python 3.8、PyTorch 1.8.1 + CUDA 10.1、DGL CUDA 10.1、DGL-LifeSci 0.2.9 和 RDKit 2022.09.4。

```bash
cd HyCliffFlow
conda env create -f requirements.yml
conda activate HyCliffFlow
```

验证安装：

```bash
python -c "import torch, dgl, dgllife, rdkit; print(torch.__version__, dgl.__version__)"
```

环境文件中的 DGL 是 CUDA 专用版本。CPU 环境或不同 CUDA 版本需要安装相互兼容的 PyTorch 和 DGL。

## 数据集

| 数据集 | 分子对数量 | 正样本 | 负样本 |
| --- | ---: | ---: | ---: |
| thrombin | 4,725 | 317 | 4,408 |
| mu_opioid_receptor | 7,316 | 219 | 7,097 |
| melanocortin_receptor_4 | 5,861 | 111 | 5,750 |

每个 `data/<target_name>_mmps.csv` 包含：

| 字段 | 含义 |
| --- | --- |
| `molregno1`、`molregno2` | 分子标识符 |
| `smiles1`、`smiles2` | 两个完整分子的 SMILES |
| `substituent1`、`substituent2` | 两个匹配取代基的 SMILES |
| `core` | 公共分子核心 |
| `standard_value_1`、`standard_value_2` | 原始活性值 |
| `pKi_1`、`pKi_2` | 转换后的活性值 |
| `delta` | 分子对活性差异 |
| `label` | 二分类活性悬崖标签 |

训练时，MMP 会交换两个完整分子，SUB 会交换两个取代基，作为顺序增强。

## 使用方法

当前可执行入口会依次处理三个内置靶点。

### 基础模型

```bash
python main.py --model mmp --random_seed 42
python main.py --model sub --random_seed 42
```

### 流匹配模式

```bash
# Euclidean FM
python main.py --model mmp --transport-mode abp --FM_lamda 0.1 --random_seed 42

# HRCFM
python main.py --model mmp --transport-mode residual --FM_lamda 0.1 --random_seed 42

# ABP 消融
python main.py --model mmp --transport-mode abp --FM_lamda 0.1 --random_seed 42
```

三种模式同样支持 `--model sub`。

### AXV

```bash
python main.py --model mmp --split_mode axv --axv_p 5 --axv_repeats 10 --random_seed 42
```

> [!IMPORTANT]
> `args.py` 会解析 `--target_name`，但 `main.py` 底部的可执行入口会将其替换为三个内置靶点。运行单个靶点时，请修改该列表，或者将 `config["TARGET_NAME"]` 设为单个字符串后调用 `main(config)`。

## 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--model` | `mmp` | `mmp` 或 `sub` |
| `--target_name` | `thrombin` | 数据集靶点，注意上面的多靶点说明 |
| `--random_seed` | 随机整数 | 数据划分和训练随机种子 |
| `--batch_size` | `64` | Batch 大小 |
| `--early_stopping_patience` | `80` | 验证早停耐心轮数 |
| `--weight_decay` | `0.001` | Adam 权重衰减 |
| `--drop_out` | `0.2` | Dropout 概率 |
| `--device` | 有 CUDA 时为 `cuda:0`，否则为 `cpu` | Torch 设备 |
| `--transport-mode` | `none` | `none`、`residual`、`rcfm` 或 `abp` |
| `--FM_lamda` | `0.1` | 辅助损失权重 |
| `--split_mode` | `fivefold` | `fivefold` 或 `axv` |
| `--axv_p` | `5` | AXV 留出化合物池比例分母 |
| `--axv_repeats` | `10` | AXV 重复次数 |
| `--conformer_seed` | `20260415` | RDKit 构象随机种子 |
| `--conformer_version` | `rdkit_etkdg_v1` | 缓存版本 |
| `--conformer_cache_dir` | `./data/3d_cache` | 缓存目录 |
| `--rebuild_conformer_cache` | 关闭 | 重新生成构象 |

## 训练与评估

### 五折

- 使用带随机打乱的分层五折划分。
- 每折留出一份作为测试集。
- 从剩余数据中划分 10% 作为验证集。
- 类别过少时，验证集回退为非分层划分。
- 每折根据训练数据重新计算类别权重。

### AXV

- 从独立化合物中抽取约 `1 / axv_p` 构成留出池。
- 两个分子都不在留出池中的分子对用于训练。
- 只有一个分子被留出时归入 **compound-out**。
- 两个分子都被留出时归入 **both-out**。
- 使用不同随机种子重复划分并计算平均结果。

### 优化与指标

- Adam，学习率 `0.001`。
- 最多训练 `1000` 轮。
- 带类别权重的二元交叉熵。
- 根据验证损失早停。
- 指标：BA、TPR、TNR、F1、MCC 和 ROC-AUC。
- 主评估阈值为 `0.5`。

## 三维构象缓存

训练前，`main.py` 会规范化独立结构并预生成 RDKit 构象。缓存键包含片段类型、规范化 SMILES、构象版本和随机种子。

缓存位于 `data/3d_cache/`，并已被 Git 忽略。MMP 缓存完整分子；SUB 缓存取代基，公共核心不加载三维坐标。

代码会检测缺失、失败、损坏或原子数不匹配的缓存，并给出明确错误。强制重新生成：

```bash
python main.py --rebuild_conformer_cache
```

## 输出

验证损失最优的模型保存为：

```text
result/<model>_<target_name>.tar
```

训练进度、构象统计、验证损失和评估指标会输出到标准输出。运行日志可以存放在 `logs/`；该目录已被 Git 忽略。

## 复现说明

- 显式传入 `--random_seed`，因为其默认值会在启动时随机生成。
- 固定 `--conformer_seed` 和 `--conformer_version`。
- 记录模型分支、流匹配模式、数据划分方式和依赖环境。
- 当前 `requirements.yml` 固定了较旧的 CUDA 软件栈，环境变化可能影响复现。

## 常见问题

### 缺少 DGL 或 DGL-LifeSci

激活 Conda 环境，并确认 DGL 与 PyTorch、CUDA 版本匹配。

### 缺少 `graph.ndata["pos"]`

通过 `main.py` 启动训练，确保在加载图之前完成构象预处理，并检查 `--conformer_cache_dir`。

### 构象生成失败

检查 `[3D]` 错误信息和输入 SMILES。修改 RDKit 或构象设置后重新生成缓存。

### CUDA 或动态库错误

使用兼容 CUDA 10.1 的驱动，或者为当前平台安装匹配的 PyTorch 和 DGL。
