import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.cluster import KMeans
import logging
import sys

class PrototypeManager:
    """
    【创新点 2 & 3 核心管理器】全局原型生成与管理
    
    职责：
    1. 遍历公共数据集 (Public Dataloader)，提取特征。
    2. 执行 K-Means 聚类生成全局原型 (Global Prototypes)。
    3. 维护原型的跨轮次稳定性 (Warm-start)。
    
    严格约束：
    - 输入数据必须是双视图格式: ((view1, view2), target)。
    - 模型必须是 BYOL 架构，forward(x, x) 返回 (z, p, t)。
    - 聚类对象是 Online Encoder 的 Projection 输出 (z)。
    """
    
    def __init__(self, config, device='cpu'):
        """
        Args:
            config (dict): 配置字典，需包含 'n_prototypes'。
            device (str): 运算设备。
        """
        self.n_clusters = config.get('n_prototypes', 10)
        self.device = device
        self.current_prototypes = None 
        self.logger = logging.getLogger("PrototypeManager")

    def generate_prototypes(self, model, dataloader):
        """
        基于当前全局模型和公共数据生成新原型。
        
        Args:
            model (nn.Module): 全局模型。必须实现 forward(x1, x2) -> (z1, p1, z2)。
            dataloader (DataLoader): 公共数据集加载器。Batch 必须是 ((v1, v2), label) 格式。
            
        Returns:
            prototypes (Tensor): [n_clusters, feat_dim] 更新后的原型。
        """
        model.eval()
        model.to(self.device)
        
        all_features = []
        
        # 1. 特征提取 (Feature Extraction)
        # 严格模式：不进行 try-except 或 isinstance 猜测
        with torch.no_grad():
            for batch_idx, batch_data in enumerate(dataloader):
                # [事实 1] 自监督 Dataloader 返回结构严格为: ((view1, view2), labels)
                # 我们解包出 views 和 labels
                views, _ = batch_data
                
                # [事实 2] views 是一个包含两个 Tensor 的列表或元组: [view1, view2]
                # 我们只取第一个视图用于聚类，因为两个视图语义是相似的
                view1 = views[0]
                view1 = view1.to(self.device)
                
                # [事实 3] FedSTARModel 的 forward 接口需要两个输入 (BYOL 逻辑)
                # 为了提取 view1 的 online_projection，我们构造 forward(view1, view1)
                # 并明确要求模型返回三元组: (online_proj, online_pred, target_proj)
                online_proj, _, _ = model(view1, view1)
                
                # [事实 4] 聚类应在单位超球面上进行 (与 L_struct 和 L_relax 的定义保持一致)
                feature = F.normalize(online_proj, dim=1)
                
                all_features.append(feature.cpu().numpy())
                
        # 拼接所有 Batch 的特征: [Total_Samples, Feat_Dim]
        if len(all_features) == 0:
             raise ValueError("Public dataloader is empty! Cannot generate prototypes.")
             
        features_np = np.concatenate(all_features, axis=0)
        
        # 2. 执行聚类 (Clustering)
        # [事实 5] 必须使用 Warm-start 保证原型 ID 的语义在不同轮次间不漂移
        if self.current_prototypes is not None:
            # 使用上一轮原型作为初始中心
            init_centers = self.current_prototypes.cpu().numpy()
            
            # 严格检查维度一致性
            if init_centers.shape[1] != features_np.shape[1]:
                 raise RuntimeError(
                     f"Feature dimension mismatch! Previous: {init_centers.shape[1]}, "
                     f"Current: {features_np.shape[1]}. Model architecture might have changed."
                 )
            
            # 初始化策略: 指定中心
            init_method = init_centers
            # 当指定中心时，n_init 应设为 1，避免 sklearn 警告并节省时间
            n_init = 1 
        else:
            # 首次运行: k-means++
            init_method = 'k-means++'
            n_init = 10

        # 执行 KMeans
        kmeans = KMeans(
            n_clusters=self.n_clusters, 
            init=init_method, 
            n_init=n_init,
            random_state=42 
        )
        kmeans.fit(features_np)
            
        # 3. 结果转换
        new_centers = kmeans.cluster_centers_
        
        # 转回 Tensor
        self.current_prototypes = torch.from_numpy(new_centers).float().to(self.device)
        
        # [事实 6] 原型必须归一化，因为计算 Loss 时使用的是 Cosine 相似度 (Dot product of normalized vectors)
        self.current_prototypes = F.normalize(self.current_prototypes, dim=1)
        
        self.logger.info(f"Prototypes updated. Shape: {self.current_prototypes.shape}")
        
        return self.current_prototypes

    def get_prototypes(self):
        """获取当前缓存的原型 (用于发送给客户端)"""
        if self.current_prototypes is None:
            return None
        return self.current_prototypes.detach().clone()


# =============================================================================
# 功能性测试 (Functional Verification)
# =============================================================================
if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)
    print("Running strict functional tests for modules/prototype_manager.py ...")

    # 1. 模拟环境
    device = 'cpu' # 测试使用 CPU
    mock_config = {'n_prototypes': 5}
    
    # 2. 模拟严格符合接口的 Model
    class StrictMockModel(nn.Module):
        def __init__(self, feat_dim=128):
            super().__init__()
            # 使用确定性的 Linear 层，不加 Bias，确保输入输出线性映射关系
            self.net = nn.Linear(32, feat_dim, bias=False)
            # 初始化为单位矩阵扩展，保证特征空间结构不被打乱
            with torch.no_grad():
                nn.init.eye_(self.net.weight)
        
        def forward(self, x1, x2):
            # 严格模拟 BYOL 返回: (online_proj, online_pred, target_proj)
            feat1 = self.net(x1)
            return feat1, feat1, feat1

    model = StrictMockModel().to(device)
    
    # 3. 模拟严格符合接口的 DataLoader (构造有结构的聚类数据)
    # 我们构造 5 个明显的簇，避免纯噪声导致 KMeans 不稳定
    mock_dataloader = []
    
    # 定义 5 个簇中心 (在 32 维空间中)
    cluster_centers = torch.randn(5, 32) * 5.0 
    
    for i in range(5):
        # 每个 Batch 代表一个簇，加一点点噪声
        noise = torch.randn(4, 32) * 0.1
        v1 = cluster_centers[i].unsqueeze(0).repeat(4, 1) + noise
        
        # v2 类似
        noise2 = torch.randn(4, 32) * 0.1
        v2 = cluster_centers[i].unsqueeze(0).repeat(4, 1) + noise2
        
        # 伪标签
        label = torch.full((4,), i)
        
        # 结构: ((view1, view2), label)
        mock_dataloader.append(((v1, v2), label))
        
    # 4. 初始化管理器
    manager = PrototypeManager(mock_config, device=device)
    
    # --- 测试 1: 首次生成 ---
    print("\n--- Test 1: Initial Generation ---")
    protos = manager.generate_prototypes(model, mock_dataloader)
    
    # 验证形状
    assert protos.shape == (5, 128)
    # 验证归一化
    assert torch.allclose(torch.norm(protos, dim=1), torch.ones(5), atol=1e-5)
    print("Generation successful.")
    
    # --- 测试 2: 稳定性 (Warm-start) ---
    print("\n--- Test 2: Warm-start Stability ---")
    # 再次运行，输入数据不变。由于数据有明显的聚类结构且使用了 Warm-start，原型应该非常稳定。
    protos_2 = manager.generate_prototypes(model, mock_dataloader)
    
    # 计算差异 (L2 距离之和)
    diff = torch.norm(protos - protos_2).sum().item()
    print(f"Prototype drift: {diff:.6f}")
    
    # 对于结构化良好的数据，Warm-start 后差异应该极小 (接近 0)
    assert diff < 1e-4, "Prototypes should remain stable with same structured data and warm-start."
    
    print("\nAll strict functional tests passed.")