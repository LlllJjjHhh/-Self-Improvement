"""
GAN 训练脚本
MNIST 手写数字生成
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
from tqdm import tqdm

from gan import Generator, Discriminator


# 超参数
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
z_dim = 100
batch_size = 64
lr = 0.0002
epochs = 50
save_dir = "./checkpoints"
sample_dir = "./samples"

os.makedirs(save_dir, exist_ok=True)
os.makedirs(sample_dir, exist_ok=True)

# 数据预处理
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.MNIST(
    root="./data",
    train=True,
    transform=transform,
    download=True
)

dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

# 初始化模型
G = Generator(z_dim=z_dim).to(device)
D = Discriminator().to(device)

# 损失函数和优化器
criterion = nn.BCELoss()
opt_G = optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
opt_D = optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

# 固定噪声用于生成样本
fixed_noise = torch.randn(64, z_dim).to(device)

print(f"Starting training on {device}...")
print(f"Epochs: {epochs}, Batch size: {batch_size}, Learning rate: {lr}")

# 训练循环
for epoch in range(epochs):
    G.train()
    D.train()
    total_loss_G = 0
    total_loss_D = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
    for batch_idx, (real, _) in enumerate(pbar):
        batch_size = real.size(0)
        real = real.to(device)
        
        # 标签
        real_labels = torch.ones(batch_size, 1).to(device)
        fake_labels = torch.zeros(batch_size, 1).to(device)
        
        # ========== 训练判别器 ==========
        # 真实样本
        D_real = D(real)
        loss_real = criterion(D_real, real_labels)
        
        # 生成样本
        noise = torch.randn(batch_size, z_dim).to(device)
        fake = G(noise)
        D_fake = D(fake)
        loss_fake = criterion(D_fake, fake_labels)
        
        # 反向传播
        loss_D = loss_real + loss_fake
        opt_D.zero_grad()
        loss_G = loss_D.backward()
        opt_D.step()
        
        # ========== 训练生成器 ==========
        noise = torch.randn(batch_size, z_dim).to(device)
        fake = G(noise)
        D_fake = D(fake)
        # 生成器希望判别器把假样本判为真
        loss_G = criterion(D_fake, real_labels)
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
        
        total_loss_D += loss_D.item()
        total_loss_G += loss_G.item()
        
        pbar.set_postfix({
            "loss_D": f"{loss_D.item():.4f}",
            "loss_G": f"{loss_G.item():.4f}"
        })
    
    avg_loss_D = total_loss_D / len(dataloader)
    avg_loss_G = total_loss_G / len(dataloader)
    print(f"Epoch {epoch+1}/{epochs}: Avg loss D = {avg_loss_D:.4f}, Avg loss G = {avg_loss_G:.4f}")
    
    # 保存样本
    if (epoch + 1) % 5 == 0:
        G.eval()
        with torch.no_grad():
            generated = G(fixed_noise).cpu()
        
        fig, axes = plt.subplots(8, 8, figsize=(8, 8))
        for i, ax in enumerate(axes.flat):
            ax.imshow(generated[i].squeeze(), cmap="gray")
            ax.axis("off")
        
        plt.tight_layout()
        plt.savefig(f"{sample_dir}/epoch_{epoch+1}.png", dpi=100)
        plt.close()
        
        # 保存模型
        torch.save({
            "epoch": epoch + 1,
            "G_state_dict": G.state_dict(),
            "D_state_dict": D.state_dict(),
            "opt_G_state_dict": opt_G.state_dict(),
            "opt_D_state_dict": opt_D.state_dict(),
            "loss_G": avg_loss_G,
            "loss_D": avg_loss_D
        }, f"{save_dir}/gan_epoch_{epoch+1}.pth")
        print(f"Saved checkpoint and sample for epoch {epoch+1}")

print("Training completed!")
