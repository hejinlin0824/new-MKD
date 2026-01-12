# FedSTAR: Federated Structural & Adaptive Regularization

## 1. 项目概述 (Project Overview)
本项目复现并改进了 **NeurIPS 2024** 的论文 **FedMKD**。针对异构联邦学习 (Heterogeneous FL) 中存在的问题。

本代码库围绕一个“铁三角”逻辑构建，实现了以下三个核心创新点：

1.  **Innov 1 (Server): 宽松对比正则化 (Relaxed Contrastive Regularization)**
    * *定位*：防守（物理防御）。
2.  **Innov 2 (Server): 基于原型的结构化蒸馏 (Structural Distillation)**
    * *定位*：建设（宏观语义对齐）。
3.  **Innov 3 (Client): 原型引导的本地语义注入 (Prototype-Guided Injection)**
    * *定位*：反馈（本地矫正）。

## 3. 详细文件解析 (Detailed Documentation)

### 3.1 `modules/losses.py` (核心弹药库)
这是整个项目的灵魂文件，定义了所有数学公式。

#### **RelaxedContrastiveLoss (创新点1)**
* **功能**: 计算特征空间的均匀性损失 $L_{relax}$。
* **公式**:
    $$\log\left(\frac{1}{B(B-1)}\sum \exp(-t \cdot \|z_{i}-z_{j}\|^{2})\right)$$
* **为什么要这么做?**
    * FedMKD 的蒸馏容易让全局模型模仿“差生”（数据差的客户端），导致特征缩成一点（坍塌）。
    * 这个 Loss 像弹簧一样，强制特征在超球面上散开，保证特征的多样性，即使没有负样本。

#### **Structural DistillationLoss (创新点2)**
* **功能**: 计算 KL 散度，对齐“全局模型”和“客户端聚合模型”相对于原型的概率分布。
* **公式**: $KL(P_{student} || P_{teacher\_agg})$
* **为什么要这么做?**
    * 单纯拉近特征向量（FedMKD的做法）是不够的。我们需要让全局模型学到结构化知识（例如：这张图离“猫原型”近，离“狗原型”远）。这建立了一张全局语义地图。

#### **PrototypeInjectionLoss (创新点3)**
* **功能**: 客户端本地训练时，将特征拉向最近的全局原型。
* **机制**: Argmax 生成伪标签 -> 计算 CrossEntropy。
* **为什么要这么做?**
    * 解决 Non-IID 问题。客户端 A 没见过“飞机”，但服务器发下来的原型告诉它“飞机的特征应该长这样”。这在本地训练阶段就预先纠正了模型的视界偏差。

#### **MKDDistillationLoss**
* **功能**: FedMKD 的基线蒸馏 Loss，利用 Attention 聚合多教师特征。

### 3.2 `modules/prototype_manager.py` (原型管理器)
这是连接 Server 和 Client 的桥梁。

* **`generate_prototypes(model, dataloader)`**: 利用公共数据，通过全局模型提取特征，运行 K-Means 聚类生成 K 个原型。
* **关键技术: Warm-start (热启动)**。
    * 每次聚类时，使用上一轮的原型作为 K-Means 的初始中心。
    * **为什么?** 联邦学习中模型每轮都在变，如果不固定初始化，Cluster 0 这一轮代表“猫”，下一轮可能代表“车”。热启动保证了语义锚点的跨轮次稳定性。

### 3.3 `models/` (模型架构)

#### `encoders.py`
* **功能**: 定义 `ResNet18CIFAR` 和 `VGG9CIFAR`。
* **特殊处理**: 将 ResNet18 第一层的 7×7 卷积改为 3×3，并去掉了第一个 MaxPool。
    * **为什么?** 原版 ResNet 是为 ImageNet (224x224) 设计的，在 CIFAR (32x32) 上如果下采样太快，特征图会变成 1x1，丢失所有信息。

#### `fedstar_model.py`
* **功能**: 封装 BYOL 架构，包含 Online Network 和 Target Network。
* **关键函数**: `update_target_network(momentum)`
    * 实现 EMA (指数移动平均) 更新: $\theta_{target} = m \cdot \theta_{target} + (1-m) \cdot \theta_{online}$。
    * **为什么?** BYOL 只有正样本，没有负样本，必须依靠 Target Network 的滞后更新来防止模型输出常数解 (Collapse)。

### 3.4 `algorithms/server.py` (服务器大脑)
负责协调聚合与蒸馏。

* **`distill(client_models)`**: 这是最复杂的函数，融合了创新点 1 和 2。
    * **流程**:
        1.  生成原型 (`prototype_manager`)。
        2.  让 Student (Global) 和 Teachers (Clients) 跑公共数据。
        3.  计算 $L_{relax}$ (Innov 1): 约束 Student 特征分布均匀。
        4.  计算 $L_{struct}$ (Innov 2): 计算 Student 和 Teachers 的原型分布，并用 MKD 的 Attention 权重聚合 Teachers 的分布，最后做 KL 散度。
        5.  反向传播更新 Student。

### 3.5 `algorithms/client.py` (客户端手脚)
负责本地训练。

* **`train(..., current_round)`**: 在私有数据上跑 BYOL。
* **关键逻辑: Warm-up (预热)**
    * `if current_round > warm_up_round: use L_inj`
    * **为什么?** 训练初期（前几轮），全局模型还是一团糟，生成的原型也是垃圾。如果这时候强行让客户端跟随原型 (Innov 3)，会被带偏。所以我们设置了预热期，等原型稳定了再开启注入。

### 3.6 `main.py` (指挥官)
负责全流程编排。

* **`partition_data`**: 使用 Dirichlet 分布 ($\beta=0.5$) 划分数据，模拟真实的 Non-IID 场景。
* **`run_linear_evaluation`**:
    * **为什么需要它?** 自监督学习 (SSL) 的模型没有分类头，不能直接测准确率。
    * **做法**: 冻结训练好的 Encoder，在上面训练一个简单的线性分类器 (Linear Probe)，以此评估特征提取的好坏。这是 SSL 领域的标准评估协议。

## 4. 如何运行 (How to Run)

在项目根目录下，使用以下命令启动实验：

```bash
# 示例：5个客户端，跑20轮，启用所有创新点
python main.py \
    -n_clients 5 \
    -n_rounds 20 \
    -dataset cifar10 \
    -beta 0.5 \
    -lam 0.5 \
    -alpha 0.5 \
    -warm_up_round 5