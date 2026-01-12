import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
import sys
import copy
import logging

# =============================================================================
# 路径修复逻辑：确保能找到项目根目录
# =============================================================================
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.append(project_root)

# 导入真实模块
from models.fedstar_model import FedSTARModel
from modules.losses import PrototypeInjectionLoss, BYOLLoss

class FedSTARClient:
    """
    FedSTAR 客户端控制器。
    
    职责：
    1. 接收全局模型和全局原型。
    2. 在私有数据上执行 BYOL 本地训练。
    3. [创新点 3] 执行原型引导的本地语义注入 (L_inj)。
    """

    def __init__(self, client_id, config, train_loader, device='cpu'):
        """
        Args:
            client_id (int/str): 客户端唯一标识。
            config (dict): 超参数配置 (lr, epochs, warm_up, alpha 等)。
            train_loader (DataLoader): 本地私有数据加载器 (双视图)。
            device (str): 运算设备。
        """
        self.client_id = client_id
        self.config = config
        self.train_loader = train_loader
        self.device = device
        self.logger = logging.getLogger(f"Client-{client_id}")

        # 初始化模型 (Backbone 由配置决定)
        backbone = config.get('backbone', 'resnet18')
        self.model = FedSTARModel(backbone_name=backbone).to(self.device)
        
        # 初始化损失函数
        # BYOL Loss (基础)
        self.loss_byol = BYOLLoss()
        # Injection Loss (创新点 3)
        self.loss_inj = PrototypeInjectionLoss(temperature=config.get('inj_temp', 0.1)).to(self.device)
        
        # 优化器 (仅优化 Online Network)
        # 注意：Target Network 不优化
        self.optimizer = optim.SGD(
            self.model.online_encoder.parameters(), # 包含 encoder, projector, predictor
            lr=config.get('client_lr', 0.032), 
            momentum=0.9, 
            weight_decay=5e-4
        )

    def train(self, global_state_dict, global_prototypes, current_round):
        """
        执行一轮本地训练。
        
        Args:
            global_state_dict (dict): 服务器下发的全局模型参数。
            global_prototypes (Tensor or None): 服务器下发的全局原型 [K, D]。
            current_round (int): 当前联邦轮次。
            
        Returns:
            dict: 训练后的模型参数 (state_dict)。
        """
        # ============================================================
        # 【关键修复】: 强制将模型移至指定设备
        # Server 在蒸馏结束后可能会把 Client Model 移到 CPU 以省显存
        # ============================================================
        self.model.to(self.device)

        # 1. 加载全局模型参数
        self.model.load_state_dict(global_state_dict)
        self.model.train()
        
        # 2. 配置创新点 3 (L_inj) 的开关
        warm_up_round = self.config.get('warm_up_round', 10)
        alpha = self.config.get('alpha', 0.5) # L_inj 的权重系数
        
        # 只有在预热期之后，且收到了原型时，才开启注入
        use_injection = (current_round > warm_up_round) and (global_prototypes is not None)
        
        if use_injection:
            # 确保原型在设备上，并且不需要梯度 (作为常数目标)
            global_prototypes = global_prototypes.to(self.device).detach()
        
        epochs = self.config.get('local_epochs', 5)
        
        for epoch in range(epochs):
            # 记录用于日志显示的统计量
            epoch_loss_total = 0.0
            epoch_loss_byol = 0.0
            epoch_loss_inj = 0.0
            
            for batch_idx, batch_data in enumerate(self.train_loader):
                # 解包数据 ((v1, v2), label)
                views, _ = batch_data
                view1 = views[0].to(self.device)
                view2 = views[1].to(self.device)
                
                self.optimizer.zero_grad()
                
                # --- 对称 BYOL 前向传播 ---
                
                # 路径 1: Online(v1) -> Target(v2)
                z1, p1, t2 = self.model(view1, view2)
                loss_1 = self.loss_byol(p1, t2)
                
                # 路径 2: Online(v2) -> Target(v1)
                z2, p2, t1 = self.model(view2, view1)
                loss_2 = self.loss_byol(p2, t1)
                
                loss_self = loss_1 + loss_2
                
                # --- 创新点 3: L_inj 计算 ---
                loss_inj_val = torch.tensor(0.0, device=self.device)
                
                if use_injection:
                    # 对称注入：两个视图的特征 z1, z2 都要向原型靠拢
                    l_inj_1 = self.loss_inj(z1, global_prototypes)
                    l_inj_2 = self.loss_inj(z2, global_prototypes)
                    loss_inj_val = l_inj_1 + l_inj_2
                
                # --- 总损失 ---
                loss_total = loss_self + alpha * loss_inj_val
                
                loss_total.backward()
                self.optimizer.step()
                
                # --- 关键：每步更新 Target Network ---
                self.model.update_target_network(momentum=self.config.get('ema_momentum', 0.99))
                
                # 累加日志
                epoch_loss_total += loss_total.item()
                epoch_loss_byol += loss_self.item()
                epoch_loss_inj += (alpha * loss_inj_val).item()

            # --- 打印当前 Client 的 Epoch 日志 ---
            # 这样你可以看到 loss 是否在下降
            n_batches = len(self.train_loader)
            avg_total = epoch_loss_total / n_batches
            avg_byol = epoch_loss_byol / n_batches
            avg_inj = epoch_loss_inj / n_batches
            
            # 只在第一个客户端详细打印，避免刷屏 (或者你可以全打印)
            if self.client_id == 0 or self.logger.level <= logging.DEBUG:
                self.logger.info(
                    f"Round {current_round} | Client {self.client_id} | Ep {epoch+1} | "
                    f"Loss: {avg_total:.4f} (BYOL: {avg_byol:.4f}, Inj: {avg_inj:.4f})"
                )

        # 训练结束后，把模型移回 CPU 以节省 Server 端蒸馏时的显存
        # 返回 state_dict 必须是在 CPU 上的
        self.model.cpu()
        return self.model.state_dict()


# =============================================================================
# 功能性测试 (Functional Verification)
# =============================================================================
if __name__ == "__main__":
    # 配置日志
    logging.basicConfig(level=logging.INFO)
    print("Running functional tests for algorithms/client.py ...")
    
    # 1. 模拟环境
    device = 'cpu' # 测试用 CPU
    config = {
        'backbone': 'resnet18',
        'client_lr': 0.01,
        'local_epochs': 2, # 跑2个epoch看看日志打印
        'warm_up_round': 0, # 设置为 0 以便立即测试 L_inj
        'alpha': 1.0,
        'ema_momentum': 0.99,
        'inj_temp': 0.1
    }
    
    # 2. 模拟数据 (符合 ((v1, v2), label) 格式)
    # Batch=4, 3 channel, 32x32
    mock_batch = (
        [torch.randn(4, 3, 32, 32), torch.randn(4, 3, 32, 32)], # views
        torch.randint(0, 10, (4,)) # labels
    )
    mock_loader = [mock_batch] * 3 # 模拟 3 个 batch
    
    # 3. 初始化客户端
    client = FedSTARClient(client_id=0, config=config, train_loader=mock_loader, device=device)
    
    # 4. 准备输入
    # 获取初始全局参数
    initial_state = copy.deepcopy(client.model.state_dict())
    
    # 模拟全局原型 (5个原型, 128维)
    prototypes = torch.randn(5, 128)
    
    # 5. 运行训练 (测试 L_inj 开启情况)
    print("\n--- Test: Training with Injection (Round 1 > Warmup 0) ---")
    # 测试设备转移逻辑：先把模型手动放到 CPU (虽然它本来就在CPU，但模拟Server行为)
    client.model.cpu()
    
    updated_state = client.train(initial_state, prototypes, current_round=1)
    
    # 6. 验证
    # 检查参数是否更新
    w_old = initial_state['online_encoder.conv1.weight']
    w_new = updated_state['online_encoder.conv1.weight']
    
    diff = (w_old - w_new).abs().sum().item()
    print(f"Weight update difference: {diff:.6f}")
    assert diff > 0, "Model weights did not update!"
    
    # 验证 Target Network 是否也有变化 (EMA 应该导致其变化)
    t_old = initial_state['target_encoder.conv1.weight']
    t_new = updated_state['target_encoder.conv1.weight']
    t_diff = (t_old - t_new).abs().sum().item()
    print(f"Target Network update difference: {t_diff:.6f}")
    assert t_diff > 0, "Target network did not update via EMA!"
    
    print("\nAll client functional tests passed.")