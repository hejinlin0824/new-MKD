import torch
import torch.nn as nn
import torch.nn.functional as F

class ResNet18CIFAR(nn.Module):
    """
    专为 CIFAR-10/100 (32x32) 适配的 ResNet18 骨干网络。
    
    修改点 (相对于 torchvision 标准版):
    1. conv1: kernel_size 7x7 -> 3x3, stride 2 -> 1, padding 3 -> 1.
    2. 移除了 conv1 之后的 maxpool 层。
    3. 移除了原本的 fc 层 (由外部 Projector 接管)。
    
    输出:
    - Flatten 后的特征向量 [Batch, 512]
    """
    def __init__(self):
        super(ResNet18CIFAR, self).__init__()
        
        # 标准 ResNet18 Block 定义
        def conv3x3(in_planes, out_planes, stride=1):
            return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)

        class BasicBlock(nn.Module):
            expansion = 1
            def __init__(self, inplanes, planes, stride=1, downsample=None):
                super(BasicBlock, self).__init__()
                self.conv1 = conv3x3(inplanes, planes, stride)
                self.bn1 = nn.BatchNorm2d(planes)
                self.relu = nn.ReLU(inplace=True)
                self.conv2 = conv3x3(planes, planes)
                self.bn2 = nn.BatchNorm2d(planes)
                self.downsample = downsample
                self.stride = stride

            def forward(self, x):
                residual = x
                if self.downsample is not None:
                    residual = self.downsample(x)
                out = self.conv1(x)
                out = self.bn1(out)
                out = self.relu(out)
                out = self.conv2(out)
                out = self.bn2(out)
                out += residual
                out = self.relu(out)
                return out

        self.inplanes = 64
        # 修改 1: 适应 32x32 输入的 Conv1
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # 修改 2: 移除 MaxPool
        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(BasicBlock, 64, 2, stride=1)
        self.layer2 = self._make_layer(BasicBlock, 128, 2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, 256, 2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, 512, 2, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # x = self.maxpool(x) # 移除

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x
    
    @property
    def output_dim(self):
        return 512


class VGG9CIFAR(nn.Module):
    """
    专为 CIFAR-10/100 适配的 VGG9 骨干网络。
    
    结构参考 (VGG-style):
    Block 1: 64 -> 64, MaxPool
    Block 2: 128 -> 128, MaxPool
    Block 3: 256 -> 256 -> 256, MaxPool
    Block 4: 512 -> 512 -> 512, MaxPool
    (共 8 个 Conv + Flatten) -> 特征维度 512
    
    注意：FedMKD 论文中 VGG9 用于异构设置。
    此处实现为一个紧凑的卷积堆叠，去掉了最后的全连接分类层。
    """
    def __init__(self):
        super(VGG9CIFAR, self).__init__()
        
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # CIFAR 32x32 经过 4 次 MaxPool (stride 2) 后变为 2x2
        # 512通道 * 2 * 2 = 2048
        # 但为了与 ResNet18 对齐输出维度 (或者通过 Projector 对齐)，通常接一个 AdaptiveAvgPool
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    @property
    def output_dim(self):
        return 512


# =============================================================================
# 功能性测试 (Functional Verification)
# =============================================================================
if __name__ == "__main__":
    print("Running functional tests for models/encoders.py ...")
    
    # 模拟 CIFAR-10 输入: Batch=2, Channels=3, Height=32, Width=32
    dummy_input = torch.randn(2, 3, 32, 32)
    
    # 1. 测试 ResNet18CIFAR
    print("\n--- Testing ResNet18CIFAR ---")
    resnet = ResNet18CIFAR()
    out_resnet = resnet(dummy_input)
    print(f"ResNet18 Output Shape: {out_resnet.shape}")
    
    # 验证输出维度
    assert out_resnet.shape == (2, 512), f"ResNet18 output shape mismatch! Expected (2, 512), got {out_resnet.shape}"
    # 验证是否包含 classifier (不应该包含)
    assert not hasattr(resnet, 'fc'), "ResNet18 should not have an 'fc' layer."
    print("ResNet18CIFAR test passed.")

    # 2. 测试 VGG9CIFAR
    print("\n--- Testing VGG9CIFAR ---")
    vgg = VGG9CIFAR()
    out_vgg = vgg(dummy_input)
    print(f"VGG9 Output Shape: {out_vgg.shape}")
    
    # 验证输出维度
    assert out_vgg.shape == (2, 512), f"VGG9 output shape mismatch! Expected (2, 512), got {out_vgg.shape}"
    print("VGG9CIFAR test passed.")
    
    print("\nAll model encoder tests passed.")