"""
GAN 模型定义
生成器 + 判别器
"""
import torch
import torch.nn as nn


class Generator(nn.Module):
    """生成器：从噪声生成 28x28 手写数字"""
    
    def __init__(self, z_dim=100, hidden_dim=256, output_dim=784):
        super(Generator, self).__init__()
        self.z_dim = z_dim
        
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim),
            
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim * 2),
            
            nn.Linear(hidden_dim * 2, hidden_dim * 4),
            nn.LeakyReLU(0.2),
            nn.BatchNorm1d(hidden_dim * 4),
            
            nn.Linear(hidden_dim * 4, output_dim),
            nn.Tanh()  # 输出范围 [-1, 1]，和归一化后的 MNIST 匹配
        )
    
    def forward(self, x):
        return self.net(x).view(-1, 1, 28, 28)


class Discriminator(nn.Module):
    """判别器：判断图像是真还是假"""
    
    def __init__(self, input_dim=784, hidden_dim=256):
        super(Discriminator, self).__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # 输出 [0, 1] 概率
        )
    
    def forward(self, x):
        x = x.view(-1, 784)
        return self.net(x)
