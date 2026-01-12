import torch
import torch.nn as nn
import copy
import logging
import sys
import os

# =============================================================================
# 路径修复逻辑：确保无论在哪里运行，都能找到 models 模块
# =============================================================================
# 获取当前文件所在目录 (.../FedSTAR_Project/models)
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录 (.../FedSTAR_Project)
project_root = os.path.dirname(current_dir)
# 将根目录加入 sys.path，这样就能使用 'from models.xxx' 了
if project_root not in sys.path:
    sys.path.append(project_root)

# 现在可以安全地导入了，去掉 try-except 以便暴露真实的导入错误
from models.encoders import ResNet18CIFAR, VGG9CIFAR
from models.projectors import BYOLProjectionHead, BYOLPredictionHead

class FedSTARModel(nn.Module):
    """
    FedSTAR (基于 BYOL) 的完整模型架构。
    
    包含两个逻辑部分：
    1. Online Network: Encoder + Projector + Predictor (可训练)
    2. Target Network: Encoder + Projector (冻结，EMA更新)
    """
    
    def __init__(self, backbone_name='resnet18', projection_dim=128, hidden_dim=2048):
        """
        Args:
            backbone_name (str): 'resnet18' 或 'vgg9'。
            projection_dim (int): 投影空间的维度 (默认 128)。
            hidden_dim (int): Projector/Predictor 中间层的维度。
        """
        super(FedSTARModel, self).__init__()
        
        # 1. 初始化 Online Network 组件
        self.online_encoder = self._get_encoder(backbone_name)
        feat_dim = self.online_encoder.output_dim
        
        self.online_projector = BYOLProjectionHead(in_dim=feat_dim, hidden_dim=hidden_dim, out_dim=projection_dim)
        self.predictor = BYOLPredictionHead(in_dim=projection_dim, hidden_dim=hidden_dim, out_dim=projection_dim)
        
        # 2. 初始化 Target Network 组件
        # Target Network 是 Online Network 的深拷贝
        self.target_encoder = copy.deepcopy(self.online_encoder)
        self.target_projector = copy.deepcopy(self.online_projector)
        
        # 3. 冻结 Target Network (不计算梯度)
        for param in self.target_encoder.parameters():
            param.requires_grad = False
        for param in self.target_projector.parameters():
            param.requires_grad = False
            
        self.backbone_name = backbone_name
        self.projection_dim = projection_dim

    def _get_encoder(self, name):
        if name == 'resnet18':
            return ResNet18CIFAR()
        elif name == 'vgg9':
            return VGG9CIFAR()
        else:
            raise ValueError(f"Unknown backbone name: {name}")

    def forward(self, x1, x2):
        """
        执行 BYOL 的前向传播步骤。
        
        Args:
            x1 (Tensor): 视图 1
            x2 (Tensor): 视图 2
            
        Returns:
            online_proj_1: Online Network 对 x1 的投影 z1 (用于 L_relax, L_struct)
            online_pred_1: Online Network 对 z1 的预测 p1 (用于 L_self)
            target_proj_2: Target Network 对 x2 的投影 t2 (作为 L_self 的目标)
        """
        # Online Branch: x1 -> encoder -> projector -> predictor
        online_feat_1 = self.online_encoder(x1)
        online_proj_1 = self.online_projector(online_feat_1)
        online_pred_1 = self.predictor(online_proj_1)
        
        # Target Branch: x2 -> encoder -> projector
        with torch.no_grad():
            target_feat_2 = self.target_encoder(x2)
            target_proj_2 = self.target_projector(target_feat_2)
            
        return online_proj_1, online_pred_1, target_proj_2

    @torch.no_grad()
    def update_target_network(self, momentum=0.99):
        """
        使用动量更新 Target Network 的参数。
        theta_target = m * theta_target + (1 - m) * theta_online
        
        Args:
            momentum (float): 动量系数 m (通常 0.99 或 0.996)。
        """
        # 更新 Encoder
        for param_q, param_k in zip(self.online_encoder.parameters(), self.target_encoder.parameters()):
            param_k.data = param_k.data * momentum + param_q.data * (1. - momentum)
            
        # 更新 Projector
        for param_q, param_k in zip(self.online_projector.parameters(), self.target_projector.parameters()):
            param_k.data = param_k.data * momentum + param_q.data * (1. - momentum)


# =============================================================================
# 功能性测试 (Functional Verification)
# =============================================================================
if __name__ == "__main__":
    print("Running functional tests for models/fedstar_model.py ...")
    
    # 模拟数据
    batch_size = 4
    x1 = torch.randn(batch_size, 3, 32, 32)
    x2 = torch.randn(batch_size, 3, 32, 32)
    
    # 1. 测试 ResNet18 骨架
    print("\n--- Testing with ResNet18 Backbone ---")
    model_r18 = FedSTARModel(backbone_name='resnet18')
    
    # 检查 Target Network 是否被冻结
    for p in model_r18.target_encoder.parameters():
        assert p.requires_grad is False, "Target Encoder should be frozen"
    print("Target network freeze check passed.")
    
    # 前向传播
    z1, p1, t2 = model_r18(x1, x2)
    print(f"Shapes -> z1: {z1.shape}, p1: {p1.shape}, t2: {t2.shape}")
    
    assert z1.shape == (batch_size, 128)
    assert p1.shape == (batch_size, 128)
    assert t2.shape == (batch_size, 128)
    
    # 计算 Loss (模拟)
    loss = ((p1 - t2)**2).mean()
    loss.backward()
    print("Backward pass passed.")
    
    # 2. 测试 EMA 更新
    print("\n--- Testing EMA Update ---")
    # 记录更新前的参数
    target_param_before = list(model_r18.target_encoder.parameters())[0].clone()
    online_param_before = list(model_r18.online_encoder.parameters())[0].clone()
    
    # 人为修改 Online 参数 (模拟优化器更新)
    with torch.no_grad():
        list(model_r18.online_encoder.parameters())[0].add_(0.1)
    
    # 执行 EMA 更新
    model_r18.update_target_network(momentum=0.5)
    
    target_param_after = list(model_r18.target_encoder.parameters())[0]
    
    # 验证公式: target_new = 0.5 * target_old + 0.5 * online_new
    # 注意：online_new 已经是修改后的值
    expected = target_param_before * 0.5 + list(model_r18.online_encoder.parameters())[0] * 0.5
    
    diff = (target_param_after - expected).abs().sum().item()
    print(f"EMA Update Diff: {diff:.6f}")
    assert diff < 1e-5, "EMA update logic error"
    print("EMA Update check passed.")

    # 3. 测试 VGG9 骨架
    print("\n--- Testing with VGG9 Backbone ---")
    model_vgg = FedSTARModel(backbone_name='vgg9')
    z1_v, _, _ = model_vgg(x1, x2)
    print(f"VGG Output shape: {z1_v.shape}")
    assert z1_v.shape == (batch_size, 128)
    print("VGG9 Backbone passed.")

    print("\nAll model integration tests passed.")