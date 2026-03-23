"""
GAN 推理脚本
从训练好的生成器生成手写数字
"""
import torch
import matplotlib.pyplot as plt
import os
from gan import Generator


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
z_dim = 100
checkpoint_path = "./checkpoints/gan_epoch_50.pth"
output_dir = "./output"

os.makedirs(output_dir, exist_ok=True)

# 加载模型
G = Generator(z_dim=z_dim).to(device)
checkpoint = torch.load(checkpoint_path, map_location=device)
G.load_state_dict(checkpoint["G_state_dict"])
G.eval()
print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

# 生成样本
n_rows = 5
n_cols = 5
noise = torch.randn(n_rows * n_cols, z_dim).to(device)

with torch.no_grad():
    generated = G(noise).cpu()

# 可视化
fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols, n_rows))
for i, ax in enumerate(axes.flat):
    ax.imshow(generated[i].squeeze(), cmap="gray")
    ax.axis("off")

plt.tight_layout()
output_path = f"{output_dir}/generated_samples.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved generated samples to {output_path}")
plt.show()
