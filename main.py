import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from tqdm import tqdm
from .modules import CSA
from .utils import VideoAugmenter

# ------------------------------
# 1. 配置参数（GPU 专用）
# ------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
if DEVICE.type == "cuda":
    print(f"GPU name: {torch.cuda.get_device_name(0)}")

# 训练超参数
BATCH_SIZE = 8  # 根据 GPU 显存调整（如 A100 可设 16/32）
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
NUM_FRAMES = 32  # 视频帧数（与数据集一致）
HEIGHT, WIDTH = 224, 224  # 视频分辨率
PIN_MEMORY = True  # 加速 CPU→GPU 数据传输


# ------------------------------
# 2. 数据增强模块（GPU 友好）
# ------------------------------


# ------------------------------
# 5. 数据集类（模拟手语视频数据）
# ------------------------------
class SignLanguageDataset(Dataset):
    def __init__(self, num_samples=1000):
        self.num_samples = num_samples
        # 模拟视频数据：(num_samples, 3, NUM_FRAMES, HEIGHT, WIDTH)，随机生成
        self.videos = torch.randn(num_samples, 3, NUM_FRAMES, HEIGHT, WIDTH)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.videos[idx]


# ------------------------------
# 6. 训练循环（GPU 加速 + 混合精度）
# ------------------------------
def train():
    # 初始化模型、优化器、损失函数
    model = SignLanguageRetrievalModel().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()  # 示例：表征一致性损失（根据任务调整）

    # 数据加载器（GPU 优化）
    dataset = SignLanguageDataset(num_samples=1000)
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,  # 根据 CPU 核心数调整
        pin_memory=PIN_MEMORY  # 加速 CPU→GPU 数据传输
    )

    # 混合精度训练上下文
    scaler = torch.cuda.amp.GradScaler()

    for epoch in range(NUM_EPOCHS):
        model.train()
        total_loss = 0.0

        # 使用 tqdm 显示进度条（GPU 加速时更直观）
        with tqdm(dataloader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS}") as pbar:
            for batch in pbar:
                videos = batch.to(DEVICE)  # 视频数据上移 GPU

                # 前向传播（混合精度）
                with torch.cuda.amp.autocast():
                    # 训练模式：输出稳定表征
                    train_feats = model(videos, mode="train")
                    # 示例损失：原始表征与稳定表征的一致性（根据任务调整）
                    loss = criterion(train_feats, train_feats.detach())  # 占位符，需替换为实际损失

                # 反向传播（混合精度）
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

                # 更新进度条
                pbar.set_postfix({"Loss": f"{loss.item():.4f}"})
                total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch + 1} 平均损失: {avg_loss:.4f}")

    # 保存模型（GPU 上训练的模型可直接保存，加载时自动适配设备）
    torch.save(model.state_dict(), "sign_language_model_gpu.pth")


# ------------------------------
# 7. 完整模型整合（GPU 适配）
# ------------------------------
class SignLanguageRetrievalModel(nn.Module):
    def __init__(self, pretrained_i3d_path=None):
        super().__init__()
        self.augmenter = VideoAugmenter()
        self.encoder = VideoEncoder(pretrained_i3d_path).to(DEVICE)  # 显式上移 GPU
        self.backdoor_adjuster = CSA(adjust_dim=2048).to(DEVICE)  # 显式上移 GPU

    def forward(self, video, mode="train"):
        if mode == "train":
            # 弱增强和强增强（返回 GPU 张量）
            weak_video, strong_video = self.augmenter(video)

            original_feat = self.encoder(video)  # 原始表征
            strong_feat = self.encoder(strong_video)  # 强增强表征
            stable_feat = self.backdoor_adjuster(original_feat, strong_feat)
            final_feat = (original_feat + stable_feat) / 2
            return final_feat

        elif mode == "eval":
            return self.encoder(video)


if __name__ == "__main__":
    if DEVICE.type == "cuda":
        torch.cuda.empty_cache()
    train()