import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import sys
import copy
import logging

# =============================================================================
# 路径修复逻辑
# =============================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

# 导入真实模块
from models.fedstar_model import FedSTARModel
from modules.losses import (
    RelaxedContrastiveLoss, 
    StructuralDistillationLoss, 
    MKDDistillationLoss, 
    BYOLLoss
)
from modules.prototype_manager import PrototypeManager

class FedSTARServer:
    """
    FedSTAR 服务器端控制器。
    
    核心职责：
    1. Aggregate: 聚合客户端上传的模型参数 (FedAvg)。
    2. Distill: 在公共数据上执行多教师蒸馏，融合三个创新点：
       - Innov 1: 宽松对比正则化 (L_relax) 防坍塌。
       - Innov 2: 结构化语义蒸馏 (L_struct) 对齐语义。
       - Baseline: MKD 多教师注意力蒸馏。
    3. Manage: 生成并分发全局原型 (供客户端 Innov 3 使用)。
    """

    def __init__(self, config, public_loader, device='cpu'):
        """
        Args:
            config (dict): 超参数配置。
            public_loader (DataLoader): 服务器端公共无标签数据集。
            device (str): 运算设备。
        """
        self.config = config
        self.public_loader = public_loader
        self.device = device
        self.logger = logging.getLogger("FedSTARServer")
        
        # 1. 初始化全局模型
        backbone = config.get('backbone', 'resnet18')
        self.global_model = FedSTARModel(backbone_name=backbone).to(self.device)
        
        # 2. 初始化优化器 (仅优化 Online Network)
        # 学习率通常比客户端低
        self.optimizer = optim.SGD(
            self.global_model.online_encoder.parameters(), 
            lr=config.get('server_lr', 0.032), 
            momentum=0.9, 
            weight_decay=5e-4
        )
        
        # 3. 初始化 Loss 模块
        # Innov 1: Relaxed Contrastive
        self.criterion_relax = RelaxedContrastiveLoss(
            temperature=config.get('relax_temp', 2.0)
        ).to(self.device)
        
        # Innov 2: Structural Distillation
        self.criterion_struct = StructuralDistillationLoss(
            temperature=config.get('struct_temp', 0.1)
        ).to(self.device)
        
        # Baseline: MKD
        self.criterion_mkd = MKDDistillationLoss(
            temperature=config.get('mkd_temp', 0.1)
        ).to(self.device)
        
        # Self-Supervised: BYOL
        self.criterion_byol = BYOLLoss()
        
        # 4. 初始化原型管理器
        self.prototype_manager = PrototypeManager(config, device=self.device)
        
        self.current_prototypes = None

    def aggregate_weights(self, client_weights, sample_counts):
        """
        执行标准的 FedAvg 参数聚合。
        
        Args:
            client_weights (list of dict): 客户端模型的 state_dict 列表。
            sample_counts (list of int): 每个客户端的样本数量 (用于加权)。
        """
        total_samples = sum(sample_counts)
        avg_weights = copy.deepcopy(client_weights[0])
        
        # 遍历参数字典中的每个 key
        for key in avg_weights.keys():
            # Skip tracked stats (LongTensor) usually
            if 'num_batches_tracked' in key:
                avg_weights[key] = avg_weights[key] 
                continue
            
            # 加权平均
            avg_weights[key] = avg_weights[key] * (sample_counts[0] / total_samples)
            
            for i in range(1, len(client_weights)):
                weight_i = client_weights[i][key]
                ratio = sample_counts[i] / total_samples
                avg_weights[key] += weight_i * ratio
                
        # 更新全局模型
        self.global_model.load_state_dict(avg_weights)
        return avg_weights

    def distill(self, client_models_list):
        """
        执行服务器端蒸馏 (Server-side Distillation)。
        包含 Innov 1 (L_relax) 和 Innov 2 (L_struct)。
        
        Args:
            client_models_list (list of nn.Module): 客户端模型实例列表 (Teachers)。
        """
        self.global_model.train()
        
        # ============================================================
        # 【关键修复】: 确保所有 Teacher 模型都在 GPU 上
        # ============================================================
        for cm in client_models_list:
            cm.eval()
            cm.to(self.device)
            
        # ==========================================
        # 步骤 1: 生成全局原型 (Innov 2 & 3 Pre-requisite)
        # ==========================================
        self.current_prototypes = self.prototype_manager.generate_prototypes(
            model=self.global_model,
            dataloader=self.public_loader
        )
        # 原型不需要梯度
        prototypes = self.current_prototypes.detach()

        # 超参数读取
        epochs = self.config.get('server_epochs', 1)
        beta = self.config.get('beta', 0.1)   # Relax weight
        lam = self.config.get('lambda', 0.1)  # Struct weight
        gamma = self.config.get('gamma', 1.0) # MKD weight
        
        for epoch in range(epochs):
            # 日志统计量
            meter_total = 0.0
            meter_mkd = 0.0
            meter_relax = 0.0
            meter_struct = 0.0
            meter_byol = 0.0
            
            for batch_idx, batch_data in enumerate(self.public_loader):
                # 解包数据 ((v1, v2), label)
                views, _ = batch_data
                v1 = views[0].to(self.device)
                v2 = views[1].to(self.device)
                
                self.optimizer.zero_grad()
                
                # --- 1. 全局模型 (Student) 前向传播 ---
                # 为了对称蒸馏，计算两路
                # s_z: projection (用于 distill & relax)
                # s_p: prediction (用于 byol)
                # s_t: target projection (用于 byol target)
                s_z1, s_p1, s_t2 = self.global_model(v1, v2)
                s_z2, s_p2, s_t1 = self.global_model(v2, v1)
                
                # --- 2. 基础 BYOL Loss ---
                loss_byol = self.criterion_byol(s_p1, s_t2) + self.criterion_byol(s_p2, s_t1)
                
                # --- 3. 提取 Teachers 特征 ---
                t_z1_list = []
                t_z2_list = []
                with torch.no_grad():
                    for teacher in client_models_list:
                        # Teacher 只做 Projection，不需要 Predictor
                        # forward 返回 (proj, pred, target)，我们只取 proj
                        t_z1, _, _ = teacher(v1, v1)
                        t_z2, _, _ = teacher(v2, v2)
                        t_z1_list.append(t_z1)
                        t_z2_list.append(t_z2)
                
                # Stack: [Num_Teachers, Batch, Dim]
                t_feat_1 = torch.stack(t_z1_list)
                t_feat_2 = torch.stack(t_z2_list)
                
                # --- 4. 计算蒸馏相关 Loss (Symmetric) ---
                
                def compute_distill_losses(student_z, teacher_feats):
                    """辅助函数：计算单侧视图的所有蒸馏 Loss"""
                    
                    # A. MKD Loss (Baseline)
                    # 返回 loss 和 attention weights [Batch, Num_Teachers]
                    l_mkd, attn = self.criterion_mkd(student_z, teacher_feats)
                    
                    # B. Relaxed Contrastive Loss (Innov 1)
                    # 仅约束 Student 的特征空间几何分布
                    l_relax = self.criterion_relax(student_z)
                    
                    # C. Structural Distillation Loss (Innov 2)
                    # 计算 Student 分布 P_s
                    p_s = self.criterion_struct.compute_distribution(student_z, prototypes)
                    
                    # 计算 Teachers 分布 P_t_i 并聚合
                    teacher_dists = []
                    for i in range(len(client_models_list)):
                        t_z = teacher_feats[i] # [Batch, Dim]
                        p_t = self.criterion_struct.compute_distribution(t_z, prototypes)
                        teacher_dists.append(p_t)
                    
                    teacher_dists = torch.stack(teacher_dists) # [N, B, K]
                    
                    # 使用 MKD 的 Attention 权重进行加权聚合
                    # attn: [B, N], teacher_dists: [N, B, K]
                    # Einsum: b n, n b k -> b k
                    p_t_agg = torch.einsum('bn,nbk->bk', attn, teacher_dists)
                    
                    l_struct = self.criterion_struct(p_s, p_t_agg)
                    
                    return l_mkd, l_relax, l_struct

                # 计算 View 1 的 Loss
                mkd1, relax1, struct1 = compute_distill_losses(s_z1, t_feat_1)
                # 计算 View 2 的 Loss
                mkd2, relax2, struct2 = compute_distill_losses(s_z2, t_feat_2)
                
                loss_mkd = mkd1 + mkd2
                loss_relax = relax1 + relax2
                loss_struct = struct1 + struct2
                
                # --- 5. 总 Loss ---
                loss_total = loss_byol + \
                             gamma * loss_mkd + \
                             beta * loss_relax + \
                             lam * loss_struct
                             
                loss_total.backward()
                self.optimizer.step()
                
                # 更新 Target Network
                self.global_model.update_target_network()
                
                # 累加统计
                meter_total += loss_total.item()
                meter_byol += loss_byol.item()
                meter_mkd += (gamma * loss_mkd).item()
                meter_relax += (beta * loss_relax).item()
                meter_struct += (lam * loss_struct).item()

            # --- 打印 Server 端日志 ---
            n_batches = len(self.public_loader)
            self.logger.info(
                f"Server Distillation | Epoch {epoch+1} | "
                f"Total: {meter_total/n_batches:.4f} "
                f"(BYOL: {meter_byol/n_batches:.4f}, MKD: {meter_mkd/n_batches:.4f}, "
                f"Relax: {meter_relax/n_batches:.4f}, Struct: {meter_struct/n_batches:.4f})"
            )
        
        # 释放 Teachers 显存
        # 移回 CPU，以便 Client 下一轮训练时再次 to(device)
        for cm in client_models_list:
            cm.to('cpu')

    def get_prototypes(self):
        """获取当前原型供下发"""
        if self.current_prototypes is None:
            return None
        return self.current_prototypes.detach().cpu()
        
    def get_global_model(self):
        return self.global_model


# =============================================================================
# 功能性测试 (Functional Verification)
# =============================================================================
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Running functional tests for algorithms/server.py ...")
    
    # 1. 模拟配置
    device = 'cpu'
    config = {
        'backbone': 'resnet18',
        'server_lr': 0.01,
        'server_epochs': 2, # 跑2个epoch测试日志
        'beta': 0.5,    # Relax weight
        'lambda': 0.5,  # Struct weight
        'gamma': 1.0,   # MKD weight
        'n_prototypes': 5,
        'relax_temp': 2.0,
        'struct_temp': 0.1,
        'mkd_temp': 0.1
    }
    
    # 2. 模拟公共数据 loader
    mock_batch_data = []
    for _ in range(5):
        v1 = torch.randn(4, 3, 32, 32)
        v2 = torch.randn(4, 3, 32, 32) # View 2
        lbl = torch.randint(0, 10, (4,))
        mock_batch_data.append(((v1, v2), lbl))
        
    # 3. 初始化 Server
    server = FedSTARServer(config, mock_batch_data, device=device)
    
    # 4. 测试聚合 (Aggregation)
    print("\n--- Test: Aggregation ---")
    w1 = copy.deepcopy(server.global_model.state_dict())
    w2 = copy.deepcopy(server.global_model.state_dict())
    
    with torch.no_grad():
        w2['online_encoder.conv1.weight'].add_(1.0)
        
    avg_w = server.aggregate_weights([w1, w2], sample_counts=[50, 50])
    
    diff = (avg_w['online_encoder.conv1.weight'] - w1['online_encoder.conv1.weight']).abs().mean().item()
    print(f"Aggregation Diff (Expected ~0.5): {diff:.4f}")
    assert abs(diff - 0.5) < 1e-5, "Aggregation logic error"
    
    # 5. 测试蒸馏 (Distillation - Innov 1 & 2)
    print("\n--- Test: Server Distillation ---")
    teacher1 = FedSTARModel('resnet18')
    teacher2 = FedSTARModel('resnet18')
    
    # 手动放到 CPU 模拟 Client 端行为
    teacher1.cpu()
    teacher2.cpu()
    
    # 运行蒸馏
    server.distill([teacher1, teacher2])
    
    # 检查原型是否生成
    protos = server.get_prototypes()
    print(f"Generated Prototypes Shape: {protos.shape}")
    assert protos.shape == (5, 128)
    
    print("\nAll server functional tests passed.")