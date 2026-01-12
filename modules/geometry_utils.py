import torch
import torch.nn as nn
import torch.nn.functional as F

def pairwise_euclidean_distance(x, y):
    """
    计算两组向量之间的成对欧氏距离平方矩阵。
    
    Args:
        x (Tensor): [M, D]
        y (Tensor): [N, D]
        
    Returns:
        dist_sq (Tensor): [M, N] 矩阵，其中 dist_sq[i, j] = ||x[i] - y[j]||^2
        
    Mathematical Trick:
    ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
    这样可以用矩阵乘法加速计算。
    """
    # x_norm_sq: [M, 1]
    x_norm_sq = (x**2).sum(dim=1).view(-1, 1)
    
    # y_norm_sq: [1, N]
    y_norm_sq = (y**2).sum(dim=1).view(1, -1)
    
    # inner_prod: [M, N]
    inner_prod = torch.mm(x, y.t())
    
    # dist_sq: [M, N]
    dist_sq = x_norm_sq + y_norm_sq - 2.0 * inner_prod
    
    # 数值稳定性处理：防止浮点误差导致负数
    dist_sq = torch.clamp(dist_sq, min=0.0)
    
    return dist_sq

def sinkhorn_loss(x, y, epsilon=0.05, n_iters=3):
    """
    计算 Sinkhorn 距离 (Optimal Transport 的熵正则化版本)。
    
    如果不想使用 Argmax (硬分配) 进行原型注入 (Innov 3)，
    可以使用 Sinkhorn 距离进行软分配，这通常能提供更平滑的梯度。
    
    Args:
        x (Tensor): [B, D] 样本特征
        y (Tensor): [K, D] 全局原型
        epsilon (float): 正则化系数
        n_iters (int): 迭代次数
        
    Returns:
        loss (Tensor): 标量距离损失
    """
    # 1. 计算代价矩阵 (Cost Matrix): 距离平方
    # C: [B, K]
    C = pairwise_euclidean_distance(x, y)
    
    # 2. 计算核矩阵 K = exp(-C / epsilon)
    K = torch.exp(-C / epsilon)
    
    # 3. Sinkhorn 迭代 (归一化行和列)
    # 初始化 u 为均匀分布
    u = torch.ones_like(K[:, 0]) / x.size(0)
    
    for _ in range(n_iters):
        # 归一化列 (v)
        v = 1.0 / (torch.mv(K.t(), u) + 1e-8)
        # 归一化行 (u)
        u = 1.0 / (torch.mv(K, v) + 1e-8)
        
    # 4. 计算最优传输计划 (Transport Plan)
    # P = diag(u) * K * diag(v)
    transport_plan = torch.diag(u) @ K @ torch.diag(v)
    
    # 5. 计算 Sinkhorn 距离: <P, C>
    loss = (transport_plan * C).sum()
    
    return loss

# =============================================================================
# 功能性测试 (Functional Verification)
# =============================================================================
if __name__ == "__main__":
    print("Running functional tests for modules/geometry_utils.py ...")
    
    # 1. 测试成对距离
    print("\n--- Testing Pairwise Euclidean Distance ---")
    # 构造简单的正交向量: [1, 0] 和 [0, 1]
    # 距离平方应该为 1^2 + 1^2 = 2
    a = torch.tensor([[1.0, 0.0]])
    b = torch.tensor([[0.0, 1.0]])
    
    dist = pairwise_euclidean_distance(a, b)
    print(f"Calculated distance sq: {dist.item()}")
    assert abs(dist.item() - 2.0) < 1e-5, "Distance calculation error"
    
    # 测试维度
    M, N, D = 5, 10, 128
    x = torch.randn(M, D)
    y = torch.randn(N, D)
    dist_mat = pairwise_euclidean_distance(x, y)
    print(f"Matrix shape: {dist_mat.shape}")
    assert dist_mat.shape == (M, N)
    print("Pairwise distance test passed.")

    # 2. 测试 Sinkhorn
    print("\n--- Testing Sinkhorn Loss ---")
    # 简单测试能否跑通梯度
    x = torch.randn(4, 128, requires_grad=True)
    y = torch.randn(5, 128, requires_grad=False) # 原型通常不需要梯度
    
    loss = sinkhorn_loss(x, y)
    print(f"Sinkhorn loss: {loss.item()}")
    
    loss.backward()
    print("Backward pass successful.")
    
    print("\nAll geometry utils tests passed.")