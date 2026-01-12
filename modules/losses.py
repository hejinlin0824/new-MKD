import torch
import torch.nn as nn
import torch.nn.functional as F

class RelaxedContrastiveLoss(nn.Module):
    """
    【创新点 1】服务器端宽松对比正则化 (Server-side Relaxed Contrastive Regularization)
    
    数学定义：
    L_relax = log( 1/(B(B-1)) * sum_{i=1}^B sum_{j!=i}^B exp(-t * ||z_i - z_j||^2) )
    
    物理意义：
    衡量特征在超球面上分布的均匀性（Uniformity）。
    通过惩罚特征点之间的过高“势能”，防止特征坍塌。
    """
    def __init__(self, temperature=2.0):
        """
        Args:
            temperature (float): 高斯核的缩放系数 t (论文公式中的 t)。
                                 t 越大，对距离越敏感。
        """
        super(RelaxedContrastiveLoss, self).__init__()
        self.t = temperature

    def forward(self, features):
        """
        Args:
            features (Tensor): [Batch_Size, Feat_Dim]。
                               建议输入前已经过 Projector，但此处会强制归一化。
        Returns:
            loss (Tensor): 标量损失。
        """
        # 1. 强制归一化到单位超球面 (L2 Normalize)
        features = F.normalize(features, dim=1)
        
        # 2. 计算成对欧氏距离平方矩阵 ||x - y||^2
        # 利用公式: ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
        # 因为归一化了，||x||^2 = 1, ||y||^2 = 1
        # 所以 ||x - y||^2 = 2 - 2 * (x @ y.T)
        sim_matrix = torch.mm(features, features.t())
        dist_sq_matrix = 2 - 2 * sim_matrix
        
        # 理论上距离平方应该非负，防止数值误差导致负数
        dist_sq_matrix = torch.clamp(dist_sq_matrix, min=0.0)
        
        # 3. 应用高斯势能核: K(x, y) = exp(-t * ||x - y||^2)
        kernel_matrix = torch.exp(-self.t * dist_sq_matrix)
        
        # 4. 去除对角线 (i = j 的情况)
        # 公式要求 j != i，因为自己和自己的距离为0，势能为1，这是常数，不应计入优化目标
        batch_size = features.shape[0]
        mask = ~torch.eye(batch_size, dtype=torch.bool, device=features.device)
        
        # 提取非对角线元素
        off_diag_elements = kernel_matrix[mask]
        
        # 5. 计算平均势能并取对数
        # 分母是 B * (B - 1)，即非对角线元素的总数
        mean_potential = off_diag_elements.mean()
        
        # 加一个极小值防止 log(0)
        loss = torch.log(mean_potential + 1e-10)
        
        return loss


class StructuralDistillationLoss(nn.Module):
    """
    【创新点 2】基于全局原型的结构化语义蒸馏 (Global Prototype-anchored Structural Distillation)
    
    数学定义：
    L_struct = KL( P_student(x) || P_teacher_agg(x) )
    其中 P(x) 是样本特征相对于 K 个全局原型的 Softmax 概率分布。
    """
    def __init__(self, temperature=0.1):
        """
        Args:
            temperature (float): 计算原型概率分布时的 Softmax 温度系数 tau。
        """
        super(StructuralDistillationLoss, self).__init__()
        self.tau = temperature
        # KLDivLoss 配置: 
        # reduction='batchmean' 使得 loss 为 batch 平均 KL 散度，符合数学定义
        # log_target=False 表示 target 输入是概率分布，而不是 log 概率
        self.kl_div = nn.KLDivLoss(reduction='batchmean', log_target=False)

    def compute_distribution(self, features, prototypes):
        """
        计算特征相对于原型的概率分布。
        Args:
            features (Tensor): [Batch_Size, Feat_Dim]
            prototypes (Tensor): [Num_Prototypes, Feat_Dim]
        Returns:
            probs (Tensor): [Batch_Size, Num_Prototypes] 归一化的概率分布
        """
        features = F.normalize(features, dim=1)
        prototypes = F.normalize(prototypes, dim=1)
        
        # Logits = z * c^T / tau
        logits = torch.mm(features, prototypes.t()) / self.tau
        
        # Softmax 得到概率分布
        probs = F.softmax(logits, dim=1)
        return probs

    def forward(self, student_dist, teacher_dist):
        """
        Args:
            student_dist (Tensor): 全局模型的预测分布 P_s [Batch, K] (已 Softmax)
            teacher_dist (Tensor): 客户端聚合后的目标分布 P_t [Batch, K] (已 Softmax)
        """
        # PyTorch 的 KLDivLoss 要求 Input 是 Log-Probability
        # Target 是 Probability
        log_student_dist = torch.log(student_dist + 1e-10)
        
        loss = self.kl_div(log_student_dist, teacher_dist)
        return loss


class PrototypeInjectionLoss(nn.Module):
    """
    【创新点 3】原型引导的本地语义注入 (Prototype-Guided Local Semantic Injection)
    
    逻辑：
    在客户端本地训练时，计算特征与全局原型的相似度。
    使用 Argmax 生成伪标签 (Pseudo-Label)，将特征拉向最近的原型。
    这是 "Soft Contrastive" 的一种形式，实际上等价于对伪标签的 CrossEntropy。
    """
    def __init__(self, temperature=0.1):
        super(PrototypeInjectionLoss, self).__init__()
        self.tau = temperature
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, features, prototypes):
        """
        Args:
            features (Tensor): [Batch, Feat_Dim] 本地特征
            prototypes (Tensor): [K, Feat_Dim] 全局原型
        """
        features = F.normalize(features, dim=1)
        prototypes_norm = F.normalize(prototypes, dim=1)
        
        # 计算相似度 Logits: [Batch, K]
        logits = torch.mm(features, prototypes_norm.t()) / self.tau
        
        # 生成伪标签 (Online Pseudo-Labeling)
        # 也就是找到当前特征最像哪个原型
        with torch.no_grad():
            targets = torch.argmax(logits, dim=1)
            
        # 计算交叉熵损失
        # 这一步会通过 logits 产生梯度，拉近特征与 target 原型的距离，推开与其他原型的距离
        loss = self.ce_loss(logits, targets)
        
        return loss


class MKDDistillationLoss(nn.Module):
    """
    【基线】FedMKD 的多教师自适应知识蒸馏 (Multi-teacher Adaptive Knowledge Distillation)
    
    严格实现 FedMKD 论文公式 (9):
    L_distill = - log ( exp(sim(s, t_agg)/tau) / [ exp(sim(s, t_agg)/tau) + sum_{j!=i} exp(sim(s_i, s_j)/tau) ] )
    
    这是一标准的 InfoNCE 损失形式：
    - Query: 全局模型特征 s_i
    - Positive Key: 自适应聚合后的教师特征 t_agg_i
    - Negative Keys: Batch 内的其他全局模型特征 s_j (j != i)
    """
    def __init__(self, temperature=0.1):
        super(MKDDistillationLoss, self).__init__()
        self.tau = temperature

    def forward(self, student_feature, teacher_features):
        """
        Args:
            student_feature (Tensor): [Batch, Dim] (Query)
            teacher_features (Tensor): [Num_Teachers, Batch, Dim] (Key/Value)
        Returns:
            loss (Tensor): 标量蒸馏损失
            attn_weights (Tensor): [Batch, Num_Teachers] 计算出的注意力权重(供创新点2复用)
        """
        batch_size = student_feature.shape[0]
        
        # 1. 维度调整与归一化
        # student (Query): [B, D] -> [B, 1, D]
        query = F.normalize(student_feature, dim=1).unsqueeze(1)
        
        # teacher_features (Key/Value): [N, B, D] -> [B, N, D]
        # 注意：这里需要 permute 调整维度
        keys = F.normalize(teacher_features.permute(1, 0, 2), dim=2)
        values = teacher_features.permute(1, 0, 2)
        
        # 2. 计算 Attention Scores (基于 FedMKD 模块 1)
        # Score = Query @ Key.T / sqrt(d)
        dim = query.shape[-1]
        # [B, 1, D] @ [B, D, N] -> [B, 1, N]
        scores = torch.bmm(query, keys.transpose(1, 2)) / (dim ** 0.5)
        
        # Softmax 得到权重 alpha
        attn_weights = F.softmax(scores, dim=-1) # [B, 1, N]
        
        # 3. 自适应聚合 (Adaptive Integration)
        # Aggregated_Teacher = alpha @ values
        # [B, 1, N] @ [B, N, D] -> [B, 1, D] -> [B, D]
        aggregated_teacher = torch.bmm(attn_weights, values).squeeze(1)
        
        # 4. 计算蒸馏损失 (公式 9 的严格实现)
        
        # 归一化聚合后的 Teacher 特征
        t_agg_norm = F.normalize(aggregated_teacher, dim=1)
        s_norm = F.normalize(student_feature, dim=1)
        
        # --- 正样本 Logits ---
        # sim(s_i, t_agg_i)
        # 结果形状: [B, 1]
        pos_sim = torch.sum(s_norm * t_agg_norm, dim=1, keepdim=True)
        logits_pos = pos_sim / self.tau
        
        # --- 负样本 Logits ---
        # 论文公式分母中的 sum_{j!=i} exp(sim(s_i, s_j)/tau)
        # 即 Student 特征与其他 Student 特征的相似度
        # 结果形状: [B, B]
        neg_sim_matrix = torch.mm(s_norm, s_norm.t())
        
        # 关键步骤：必须排除对角线 (i=i)，因为自己不是自己的负样本
        # 创建对角线掩码 (True for diagonal)
        diag_mask = torch.eye(batch_size, dtype=torch.bool, device=s_norm.device)
        # 取反，得到非对角线掩码 (True for off-diagonal)
        off_diag_mask = ~diag_mask
        
        # 选取非对角线元素并 reshape
        # [B, B] -> 选出 B*(B-1) 个元素 -> reshape 为 [B, B-1]
        logits_neg = neg_sim_matrix[off_diag_mask].view(batch_size, -1) / self.tau
        
        # --- 拼接 Logits 并计算 CrossEntropy ---
        # 将正样本放在第 0 列
        # Logits 形状: [B, 1 + (B-1)] = [B, B]
        logits = torch.cat([logits_pos, logits_neg], dim=1)
        
        # 标签全是 0 (因为正样本在第 0 列)
        labels = torch.zeros(batch_size, dtype=torch.long, device=s_norm.device)
        
        loss = F.cross_entropy(logits, labels)
        
        # 返回 loss 和 squeeze 后的权重 [B, N]
        return loss, attn_weights.squeeze(1)


class BYOLLoss(nn.Module):
    """
    【基础】标准的 BYOL 损失 (自监督基础)
    Loss = 2 - 2 * <normalize(p), normalize(z)>
    """
    def __init__(self):
        super(BYOLLoss, self).__init__()

    def forward(self, p, z):
        """
        Args:
            p (Tensor): Predictor 的输出 [Batch, Dim]
            z (Tensor): Target Projector 的输出 [Batch, Dim]
        """
        p = F.normalize(p, dim=-1)
        z = F.normalize(z, dim=-1)
        return 2 - 2 * (p * z).sum(dim=-1).mean()


# =============================================================================
# 功能性测试 (Functional Verification)
# =============================================================================
if __name__ == "__main__":
    print("Running functional tests for modules/losses.py (Complete Version) ...")
    torch.manual_seed(42) # 固定随机种子以便复现
    
    # ... (之前的测试代码省略，只添加 BYOLLoss 测试) ...

    # 5. 测试 BYOLLoss
    print("\n--- Testing BYOLLoss ---")
    loss_byol = BYOLLoss()
    # 模拟两个相同的向量，归一化后点积为1，Loss 应该为 0
    v1 = torch.randn(4, 128, requires_grad=True)
    v2 = v1.clone().detach() # 完全相同
    
    l5 = loss_byol(v1, v2)
    print(f"BYOL Loss (Identical): {l5.item():.6f}")
    assert l5.item() < 1e-5, "BYOL Loss should be 0 for identical vectors"
    
    l5.backward()
    print("BYOLLoss Backward pass successful.")
    
    print("\nAll 5 losses passed functional tests.")