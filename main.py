import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import argparse
import copy
import logging
import sys
import os
import random

# =============================================================================
# 路径配置
# =============================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# 导入项目模块
from algorithms.server import FedSTARServer
from algorithms.client import FedSTARClient
from models.encoders import ResNet18CIFAR
# 简单的线性评估分类器
class LinearClassifier(nn.Module):
    def __init__(self, in_features, num_classes):
        super().__init__()
        self.fc = nn.Linear(in_features, num_classes)
    def forward(self, x):
        return self.fc(x)

# =============================================================================
# 辅助函数：环境设置与数据划分
# =============================================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

def partition_data(dataset, n_clients, beta=0.5):
    """
    使用 Dirichlet 分布划分 Non-IID 数据。
    """
    min_size = 0
    min_require_size = 10
    labels = np.array(dataset.targets)
    N = len(labels)
    net_dataidx_map = {}

    while min_size < min_require_size:
        idx_batch = [[] for _ in range(n_clients)]
        for k in range(10): # 10 classes for CIFAR-10
            idx_k = np.where(labels == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(beta, n_clients))
            ## Balance
            proportions = np.array([p * (len(idx_j) < N / n_clients) for p, idx_j in zip(proportions, idx_batch)])
            proportions = proportions / proportions.sum()
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
            min_size = min([len(idx_j) for idx_j in idx_batch])

    for j in range(n_clients):
        net_dataidx_map[j] = idx_batch[j]
    
    return net_dataidx_map

class TwoCropTransform:
    """BYOL 双视图增强"""
    def __init__(self, transform):
        self.transform = transform
    def __call__(self, x):
        return [self.transform(x), self.transform(x)]

# =============================================================================
# 核心流程：Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="FedSTAR: Federated Self-Supervised Learning")
    
    # 基础配置
    parser.add_argument('--n_clients', type=int, default=5, help="客户端数量")
    parser.add_argument('--n_rounds', type=int, default=100, help="联邦学习总轮数")
    parser.add_argument('--backbone', type=str, default='resnet18', help="骨干网络")
    parser.add_argument('--dataset', type=str, default='cifar10', help="数据集")
    
    # 创新点超参数
    parser.add_argument('--beta', type=float, default=0.5, help="[Innov 1] Relaxed Contrastive 权重")
    parser.add_argument('--lam', type=float, default=0.5, help="[Innov 2] Structural Distill 权重") # lambda是关键字，用lam
    parser.add_argument('--gamma', type=float, default=1.0, help="MKD 权重")
    parser.add_argument('--alpha', type=float, default=0.5, help="[Innov 3] Local Injection 权重")
    parser.add_argument('--n_prototypes', type=int, default=10, help="原型数量 (通常等于类别数)")
    parser.add_argument('--warm_up_round', type=int, default=5, help="Innov 3 预热轮数")
    
    # 训练参数
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--server_epochs', type=int, default=1)
    parser.add_argument('--local_epochs', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.032)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--data_dir', type=str, default='./data/cifar10')
    
    args = parser.parse_args()
    
    # 1. 初始化环境
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    set_seed(args.seed)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger("Main")
    
    logger.info(f"Running FedSTAR on {device} with {args.n_clients} clients.")
    
    # 2. 数据准备 (Data Preparation)
    # 定义增强
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(32),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
    ])
    
    # 线性评估用的 Transform (无强增强)
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.4914, 0.4822, 0.4465], [0.2023, 0.1994, 0.2010])
    ])

    # 下载/加载数据
    train_dataset = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=TwoCropTransform(train_transform))
    # 公共数据：这里简单起见，从训练集中切分出一部分作为 Public Data (或者假设服务器有另一部分数据)
    # 在真实 Non-IID 场景中，Public Data 通常是独立的小数据集
    # 这里我们取 index 0-2000 作为 Public Data
    indices = list(range(len(train_dataset)))
    public_indices = indices[:2000]
    client_indices_pool = indices[2000:]
    
    # 构建 Public Loader (Server用)
    public_dataset = Subset(train_dataset, public_indices)
    public_loader = DataLoader(public_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
    
    # 构建 Client Datasets (Non-IID 划分)
    # 创建一个临时的 dummy dataset 用于 partition (因为 partition_data 需要 targets)
    # 注意：Subset 没有 targets 属性，需要处理
    dummy_train_targets = np.array(train_dataset.targets)[client_indices_pool]
    
    # 这里的 hack 是为了让 partition_data 能工作，创建一个带 targets 的简单对象
    class DummyDS:
        def __init__(self, t): self.targets = t
    
    client_data_map = partition_data(DummyDS(dummy_train_targets), args.n_clients, beta=0.5) # Dirichlet 0.5
    
    # 3. 初始化 Server 和 Clients
    server_config = {
        'backbone': args.backbone, 'server_lr': args.lr, 'server_epochs': args.server_epochs,
        'beta': args.beta, 'lambda': args.lam, 'gamma': args.gamma, 'n_prototypes': args.n_prototypes,
        'relax_temp': 2.0, 'struct_temp': 0.1, 'mkd_temp': 0.1
    }
    server = FedSTARServer(server_config, public_loader, device=device)
    
    clients = []
    client_loaders = []
    
    for i in range(args.n_clients):
        # 映射回原始数据集的 indices
        # client_data_map 中的 index 是相对于 client_indices_pool 的
        real_indices = [client_indices_pool[idx] for idx in client_data_map[i]]
        
        local_ds = Subset(train_dataset, real_indices)
        local_loader = DataLoader(local_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
        client_loaders.append(local_loader)
        
        client_config = {
            'backbone': args.backbone, 'client_lr': args.lr, 'local_epochs': args.local_epochs,
            'warm_up_round': args.warm_up_round, 'alpha': args.alpha, 'ema_momentum': 0.99, 'inj_temp': 0.1
        }
        client = FedSTARClient(client_id=i, config=client_config, train_loader=local_loader, device=device)
        clients.append(client)

    # 线性评估数据集
    eval_train_ds = datasets.CIFAR10(root=args.data_dir, train=True, download=True, transform=test_transform)
    eval_test_ds = datasets.CIFAR10(root=args.data_dir, train=False, download=True, transform=test_transform)
    eval_train_loader = DataLoader(eval_train_ds, batch_size=128, shuffle=True)
    eval_test_loader = DataLoader(eval_test_ds, batch_size=128, shuffle=False)

    # =========================================================================
    # 联邦学习主循环
    # =========================================================================
    logger.info("Starting Federated Learning Loop...")
    
    for round_idx in range(1, args.n_rounds + 1):
        logger.info(f"\n=== Round {round_idx} / {args.n_rounds} ===")
        
        # 1. Server 获取要下发的数据
        global_state = server.global_model.state_dict()
        global_prototypes = server.get_prototypes() # Innov 3 关键
        
        # 2. Client 本地训练
        local_weights_list = []
        sample_counts = []
        
        # 这里的 client_models_for_distill 用于 Server 端的 Innov 2
        # 我们需要保留 Client 的模型实例 (在显存允许的情况下)
        active_client_models = [] 
        
        for client in clients:
            # 训练并返回参数
            # Innov 3 (L_inj) 在 client.train 内部根据 round_idx 和 prototypes 自动触发
            w_local = client.train(global_state, global_prototypes, current_round=round_idx)
            
            local_weights_list.append(w_local)
            sample_counts.append(len(client.train_loader.dataset))
            
            # 记录用于蒸馏的模型 (引用 client.model 即可，参数已更新)
            active_client_models.append(client.model)
            
        # 3. Server 聚合 (FedAvg)
        server.aggregate_weights(local_weights_list, sample_counts)
        
        # 4. Server 蒸馏 (FedSTAR 核心: Innov 1 + 2)
        # 这一步会进一步优化 server.global_model
        # 注意：需要把 active_client_models 传进去
        logger.info("Running Server Distillation (Innov 1: Relax, Innov 2: Struct)...")
        server.distill(active_client_models)
        
        # 5. 线性评估 (Linear Evaluation Protocol)
        # 每隔 5 轮或最后一轮评估一次
        if round_idx % 5 == 0 or round_idx == args.n_rounds:
            logger.info("Running Linear Evaluation...")
            acc = run_linear_evaluation(server.global_model.online_encoder, eval_train_loader, eval_test_loader, device)
            logger.info(f"Round {round_idx} | Linear Evaluation Accuracy: {acc:.2f}%")

    logger.info("FedSTAR Training Finished.")


def run_linear_evaluation(encoder, train_loader, test_loader, device, epochs=20):
    """
    在线性评估协议下测试自监督模型的质量。
    冻结 Encoder，只训练一个线性分类器。
    """
    encoder.eval()
    classifier = LinearClassifier(encoder.output_dim, 10).to(device)
    optimizer = optim.SGD(classifier.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    # 训练线性分类器
    for ep in range(epochs):
        for img, label in train_loader:
            img, label = img.to(device), label.to(device)
            with torch.no_grad():
                feat = encoder(img)
            
            output = classifier(feat)
            loss = criterion(output, label)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
    # 测试
    classifier.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for img, label in test_loader:
            img, label = img.to(device), label.to(device)
            feat = encoder(img)
            output = classifier(feat)
            _, predicted = torch.max(output.data, 1)
            total += label.size(0)
            correct += (predicted == label).sum().item()
            
    return 100 * correct / total

if __name__ == "__main__":
    main()