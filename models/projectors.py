import torch
import torch.nn as nn
import torch.nn.functional as F

class MLPHead(nn.Module):
    """
    用于自监督学习 (BYOL/SimSiam) 的 MLP 头。
    可用作 Projection Head 或 Prediction Head。
    
    结构:
    Linear(in_dim -> hidden_dim) 
    -> BatchNorm 
    -> ReLU 
    -> Linear(hidden_dim -> out_dim)
    """
    def __init__(self, in_dim, hidden_dim=2048, out_dim=128):
        super(MLPHead, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=False),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim, bias=True) 
            # 最后一层通常没有 BN 和 ReLU (根据 BYOL 论文)
        )

    def forward(self, x):
        return self.net(x)

class BYOLProjectionHead(MLPHead):
    """
    BYOL 专用的 Projection Head。
    默认配置适合 ResNet18-CIFAR (In: 512, Hidden: 2048, Out: 128)
    """
    def __init__(self, in_dim=512, hidden_dim=2048, out_dim=128):
        super(BYOLProjectionHead, self).__init__(in_dim, hidden_dim, out_dim)

class BYOLPredictionHead(MLPHead):
    """
    BYOL 专用的 Prediction Head。
    注意：Predictor 的输入维度通常等于 Projector 的输出维度。
    结构通常是瓶颈结构 (Bottleneck) 或与 Projector 保持一致。
    这里采用与 Projector 对称的结构。
    """
    def __init__(self, in_dim=128, hidden_dim=512, out_dim=128):
        super(BYOLPredictionHead, self).__init__(in_dim, hidden_dim, out_dim)


# =============================================================================
# 功能性测试 (Functional Verification)
# =============================================================================
if __name__ == "__main__":
    print("Running functional tests for models/projectors.py ...")
    
    # 模拟 Encoder 输出特征 [Batch=32, Dim=512]
    batch_size = 32
    enc_feat_dim = 512
    proj_dim = 128
    
    dummy_input = torch.randn(batch_size, enc_feat_dim)
    
    # 1. 测试 Projector
    print("\n--- Testing BYOLProjectionHead ---")
    projector = BYOLProjectionHead(in_dim=enc_feat_dim, out_dim=proj_dim)
    print(projector)
    
    proj_out = projector(dummy_input)
    print(f"Projector Output Shape: {proj_out.shape}")
    
    assert proj_out.shape == (batch_size, proj_dim), \
        f"Shape mismatch! Expected ({batch_size}, {proj_dim}), got {proj_out.shape}"
    print("Projector test passed.")
    
    # 2. 测试 Predictor
    print("\n--- Testing BYOLPredictionHead ---")
    # Predictor 接在 Projector 后面，所以输入是 proj_dim
    predictor = BYOLPredictionHead(in_dim=proj_dim, out_dim=proj_dim)
    
    pred_out = predictor(proj_out)
    print(f"Predictor Output Shape: {pred_out.shape}")
    
    assert pred_out.shape == (batch_size, proj_dim), \
        f"Shape mismatch! Expected ({batch_size}, {proj_dim}), got {pred_out.shape}"
    print("Predictor test passed.")
    
    print("\nAll projector tests passed.")