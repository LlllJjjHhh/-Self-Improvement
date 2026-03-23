"""
工具函数
"""
import torch
import matplotlib.pyplot as plt


def save_samples(generator, epoch, fixed_noise, save_path, n_row=8):
    """保存生成样本网格"""
    generator.eval()
    with torch.no_grad():
        generated = generator(fixed_noise).cpu()
    
    fig, axes = plt.subplots(n_row, n_row, figsize=(n_row, n_row))
    for i, ax in enumerate(axes.flat):
        ax.imshow(generated[i].squeeze(), cmap="gray")
        ax.axis("off")
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


def plot_losses(losses_G, losses_D, save_path):
    """绘制损失曲线"""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    
    ax1.plot(losses_G, label="Generator Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    ax2.plot(losses_D, label="Discriminator Loss", color="orange")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()
