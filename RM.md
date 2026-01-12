# FedSTAR: Federated Structural & Adaptive Regularization

> **Towards Robust and Semantic-Aligned Federated Self-Supervised Learning** > *Based on and improved upon FedMKD (NeurIPS 2024)*

## 📖 项目简介 (Introduction)

**FedSTAR** 是一个针对资源受限和非独立同分布 (Non-IID) 场景设计的联邦自监督学习 (Fed-SSL) 框架。

现有的 SOTA 方法（如 FedMKD）在处理高度异构数据时，面临两个主要挑战：
1.  **特征坍塌 (Feature Collapse)**：全局模型在蒸馏过程中容易受到低质量客户端模型的误导，导致特征空间退化。
2.  **语义不对齐 (Semantic Misalignment)**：由于缺乏标签，不同客户端学习到的特征空间无法对齐，导致全局聚合效果不佳。

FedSTAR 通过引入**“铁三角”**正则化机制（物理防坍塌、宏观语义对齐、本地视界纠偏），有效地解决了上述问题，实现了在无标签数据上的高效协同学习。

---

## 🚀 核心创新点 (Key Innovations)

本项目在 FedMKD 的多教师蒸馏框架基础上，引入了三个核心模块：

### 1. 🛡️ 创新点 1: 服务器端宽松对比正则化 (Server-side Relaxed Contrastive Regularization)
* **位置**: Server
* **对应参数**: `--beta`
* **机制**: 引入基于高斯势能核的均匀性损失 ($L_{relax}$)。
* **作用**: 像“弹簧”一样强制全局特征在超球面上均匀分布，防止模型因为盲目模仿差生而发生**特征坍塌**。

### 2. 🏛️ 创新点 2: 基于原型的结构化蒸馏 (Prototype-anchored Structural Distillation)
* **位置**: Server
* **对应参数**: `--lam` (lambda)
* **机制**: 利用公共数据聚类生成全局原型，计算全局模型与客户端模型在原型空间上的分布差异 ($L_{struct}$)。
* **作用**: 建立一张**“全局语义地图”**，确保不同客户端上传的模型在语义结构上是对齐的（例如：猫和狗的距离关系在所有模型中应一致）。

### 3. 💉 创新点 3: 原型引导的本地语义注入 (Prototype-Guided Local Injection)
* **位置**: Client
* **对应参数**: `--alpha`
* **机制**: 将服务器生成的全局原型下发给客户端，作为本地训练的锚点 ($L_{inj}$)。
* **作用**: 解决 Non-IID 问题。即使客户端没见过某类数据，也能通过原型知道该类数据的特征分布，从而**纠正本地视界偏差**。

---

## 🛠️ 环境依赖 (Requirements)

* Python >= 3.8
* PyTorch >= 2.0.0
* Torchvision >= 0.15.0
* Scikit-learn (用于 K-Means 聚类)
* Numpy

安装命令：
```bash
pip install -r requirements.txt

# FedSTAR 用户手册与参数调优指南
> **FedSTAR User Guide & Hyperparameter Tuning Strategy**

本文档详细说明了 `main.py` 中的所有启动参数，解释了它们的作用、相互影响，并提供了针对不同实验场景（如高度异构数据、消融实验）的推荐设置。

---

## 1. 参数详解字典 (Parameter Dictionary)

### 核心创新点参数 (The "Iron Triangle")

这三个参数直接控制 FedSTAR 的三大核心模块，是实验的重中之重。

| 参数名 | 默认值 | 物理含义 | 影响分析 |
| :--- | :--- | :--- | :--- |
| **`--beta`** | `0.5` | **Innov 1 (防坍塌)**<br>控制宽松对比正则化的强度。 | **越高**：特征在超球面上分布越均匀，越难坍塌，但过高可能打散本应聚类的语义簇。<br>**越低**：对特征坍塌的抑制力变弱，如果数据量少，模型容易输出常数解。 |
| **`--lam`** | `0.5` | **Innov 2 (语义对齐)**<br>控制结构化蒸馏的强度 (Lambda)。 | **越高**：强制客户端模型学习全局的“语义地图”（原型分布），有助于纠正 Non-IID 带来的结构偏差。<br>**越低**：允许客户端保留更多个性化特征，但全局聚合效果可能变差。 |
| **`--alpha`** | `0.5` | **Innov 3 (本地注入)**<br>控制本地原型注入的强度。 | **越高**：强行将客户端特征拉向全局原型。这对严重 Non-IID 有效，但如果原型质量差（早期），会误导客户端。<br>**越低**：客户端主要依赖本地数据训练，对全局知识的利用率降低。 |

### 辅助调节参数

| 参数名 | 默认值 | 含义 | 建议 |
| :--- | :--- | :--- | :--- |
| **`--gamma`** | `1.0` | **基线蒸馏权重**<br>FedMKD 原始的注意力蒸馏强度。 | 通常保持 `1.0` 作为基准。如果发现模型无法收敛，可尝试减小至 `0.1`。 |
| **`--n_prototypes`** | `10` | **原型数量**<br>K-Means 聚类的簇数。 | **必须等于数据集的类别数**。<br>CIFAR-10 设为 10，CIFAR-100 设为 100。 |
| **`--warm_up_round`** | `5` | **预热轮次**<br>前 N 轮不启用 Innov 3。 | **至关重要**。早期全局模型很差，生成的原型是噪声。建议设为总轮数的 10%-20%。<br>过短=引入噪声；过长=起不到纠偏作用。 |

### 联邦学习基础参数

| 参数名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--n_clients` | `5` | 参与训练的客户端数量。数量越多，Non-IID 带来的挑战越大。 |
| `--n_rounds` | `20` | 通信总轮次。自监督学习通常收敛较慢，真实实验建议 `50` 或 `100`。 |
| `--local_epochs` | `5` | 客户端本地训练的轮数。太高会导致模型过拟合本地数据（Drift），太低学不到东西。 |
| `--batch_size` | `128` | 批次大小。自监督学习（对比学习）通常喜欢大 Batch Size。 |

---

## 2. 场景化配置指南 (Scenarios)

根据你的实验目的，选择合适的参数组合。

### 场景 A：严重的 Non-IID 数据 (High Heterogeneity)
**特征**：每个客户端只拥有极少数类别的样本（例如 Dirichlet Beta = 0.1）。这是 FedSTAR 最能发挥优势的场景。

* **策略**：加大 `--lam` 和 `--alpha`，利用全局原型强行纠正本地偏差。
* **推荐命令**：
    ```bash
    python main.py \
      --dataset cifar10 --n_clients 5 --n_rounds 50 \
      --beta 0.5 \
      --lam 1.0 \
      --alpha 1.0 \
      --warm_up_round 10
    ```

### 场景 B：客户端数据极少/不稳定 (Data Scarcity)
**特征**：每个客户端样本量很小。这种情况下，本地模型极易发生“特征坍塌”（输出同一个向量以降低 Loss）。

* **策略**：加大 `--beta`，强制特征散开；增加 `--warm_up_round`，因为原型生成会变慢。
* **推荐命令**：
    ```bash
    python main.py \
      --dataset cifar10 --n_rounds 50 \
      --beta 2.0 \
      --lam 0.5 --alpha 0.5 \
      --warm_up_round 15
    ```

### 场景 C：消融实验 - 验证 Innov 3 的有效性 (Ablation Study)
**目的**：证明“原型引导的本地注入”是有用的。

* **策略**：保持 Innov 1 & 2 开启，关闭 Innov 3（设为 0）。
* **推荐命令**：
    ```bash
    # 实验组 (完整版)
    python main.py --alpha 0.5 --warm_up_round 5 ...
    
    # 对照组 (无本地注入)
    python main.py --alpha 0.0 ...
    ```

### 场景 D：复现基线 FedMKD (Baseline Reproduction)
**目的**：运行原始的 FedMKD 方法作为对比。

* **策略**：关闭所有 FedSTAR 的创新点，只保留 `gamma`。
* **推荐命令**：
    ```bash
    python main.py --beta 0 --lam 0 --alpha 0 --gamma 1.0
    ```

---

## 3. 常见问题排查 (Troubleshooting)

### Q1: Loss 变成了 NaN (Not a Number)
* **原因**：通常是学习率过大，或者 `--beta` (Relaxed Loss) 设置过大导致指数爆炸。
* **解决**：
    1.  降低 `--beta` (例如从 0.5 降到 0.1)。
    2.  降低 `--lr` (从 0.032 降到 0.01)。
    3.  检查 `modules/losses.py` 中的 `epsilon` 是否够大 (代码中已加 1e-10)。

### Q2: 线性评估准确率 (Linear Eval Acc) 一直很低 (比如 10%)
* **原因 1 (坍塌)**：模型输出了常数特征。
    * *解决*：增大 `--beta`。
* **原因 2 (原型质量差)**：Innov 3 介入太早，错误的指导了客户端。
    * *解决*：增大 `--warm_up_round`。
* **原因 3 (训练不足)**：自监督学习需要很长的训练时间。
    * *解决*：增加 `--n_rounds` 或 `--local_epochs`。

### Q3: 显存不足 (CUDA Out of Memory)
* **原因**：服务器端蒸馏时，需要同时把 Global Model 和所有 Client Models 加载到显存。
* **解决**：
    1.  减小 `--batch_size` (例如 128 -> 64)。
    2.  在 `server.py` 的 `distill` 函数中，不要一次性把所有 Teacher 放入 GPU，可以分批计算（涉及代码修改），或者减少 `--n_clients`。

---

## 4. 总结：调参速查表

| 现象 | 调整方向 |
| :--- | :--- |
| **模型坍塌 (Acc ~10%)** | ⬆️ `beta` |
| **收敛极慢** | ⬆️ `local_epochs`, ⬆️ `lr` |
| **Non-IID 效果差** | ⬆️ `lam`, ⬆️ `alpha` |
| **初期训练震荡** | ⬆️ `warm_up_round` |
| **显存爆炸** | ⬇️ `batch_size`, ⬇️ `n_clients` |