# -*- coding: utf-8 -*-
"""
实验 6 改进版：用 ImageNet 预训练的 Inception-v3 微调分类 Fashion-MNIST

相对原 inception.py 的改进：
  1. 加上与 Inception_V3_Weights.DEFAULT 配套的 Normalize（原来完全没有归一化）；
     Resize 直接到 299，不裁掉服饰图像边缘。
  2. 修掉注释与代码不符的 "仅取 n %"：统一用 --ratio 控制，并打印真实样本数。
  3. 改用分层抽样，保证 10 个类别在小样本里均衡，测试准确率更稳定可比较。
  4. 训练时把辅助分类器 aux_logits 的交叉熵按 0.4 权重计入损失。
  5. 评估损失按样本数加权（reduction='sum' / 样本数），不再按 batch 数平均。
  6. 固定 Python / NumPy / Torch / CUDA 全部种子，结果可复现。
  7. 提供 --head-only：冻结主干并同时冻结 BN 统计，小样本下更稳、更省显存。
  8. 参数化 ratio / epochs / batch-size / lr / device，Windows 下 num_workers=0 安全。
  9. torchsummary、画曲线均为可选；自动保存最优权重到脚本同目录。

运行示例：
    python inception_fmnist_improved.py
    python inception_fmnist_improved.py --head-only --epochs 15 --ratio 0.02
    python inception_fmnist_improved.py --summary --batch-size 8
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CLASS_NAMES = (
    "T-shirt", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)
AUX_LOSS_WEIGHT = 0.4  # 原论文中辅助分类器的损失权重
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    """把所有随机数来源都固定下来，保证多轮实验结果可比。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_transform():
    """数据预处理：灰度 -> 3 通道 -> 299x299 -> 张量 -> ImageNet 归一化。"""
    try:
        official = models.Inception_V3_Weights.DEFAULT.transforms()
        mean, std = list(official.mean), list(official.std)
    except (AttributeError, TypeError):
        mean, std = IMAGENET_MEAN, IMAGENET_STD

    return transforms.Compose([
        # Fashion-MNIST 是单通道，复制成 3 通道以匹配预训练首层卷积
        transforms.Grayscale(num_output_channels=3),
        # 官方权重用 Resize(342)+CenterCrop(299)，但服饰图像居中且无背景，
        # 直接 Resize(299) 可避免裁掉边缘；归一化参数仍取自官方权重。
        transforms.Resize(299, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def stratified_subset(dataset, ratio: float, seed: int) -> Subset:
    """按类别等比例无放回抽样，避免小样本下类别失衡。"""
    labels = np.asarray(dataset.targets)
    rng = np.random.default_rng(seed)
    picked = []
    for cls in np.unique(labels):
        pool = np.flatnonzero(labels == cls)
        keep = max(1, int(round(len(pool) * ratio)))
        picked.extend(rng.choice(pool, size=keep, replace=False).tolist())
    rng.shuffle(picked)
    return Subset(dataset, picked)


def random_subset(dataset, ratio: float, seed: int) -> Subset:
    keep = max(1, int(round(len(dataset) * ratio)))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(dataset), size=keep, replace=False)
    return Subset(dataset, idx)


def build_model(head_only: bool, device: torch.device):
    weights = models.Inception_V3_Weights.DEFAULT
    model = models.inception_v3(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    # 带权重加载时 aux_logits 会被强制打开，AuxLogits.fc 仍是 1000 类，
    # 必须一并替换，否则辅助损失与 10 类标签对不上。
    if getattr(model, "AuxLogits", None) is not None:
        model.AuxLogits.fc = nn.Linear(model.AuxLogits.fc.in_features, len(CLASS_NAMES))

    if head_only:
        for param in model.parameters():
            param.requires_grad_(False)
        model.fc.requires_grad_(True)
        if getattr(model, "AuxLogits", None) is not None:
            model.AuxLogits.fc.requires_grad_(True)

    return model.to(device)


def set_train_mode(model, head_only: bool) -> None:
    if head_only:
        # model.eval() 会冻结 BN 的 running mean/var 与主干 dropout，
        # 小样本微调时不会被 600 张图污染预训练统计。
        model.eval()
        model.dropout.train()
        model.fc.train()
        # 注意：Inception3 仅在 self.training=True 时才产生 aux_logits，
        # 因此 head-only 模式下辅助分支不激活，损失自然只有主 logits。
    else:
        model.train()


def main_logits(output):
    """train 模式返回 InceptionOutputs 命名元组，eval 模式返回 Tensor。"""
    return output.logits if hasattr(output, "logits") else output


def maybe_plot(accs, train_losses, test_losses, outdir: Path):
    """输出两张图：准确率曲线与训练/测试损失曲线。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    epochs = range(1, len(accs) + 1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, accs, marker="o", color="tab:red", label="test accuracy")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.set_title("Fashion-MNIST / Inception-v3 fine-tune: accuracy")
    ax.legend()
    fig.tight_layout()
    acc_path = outdir / "accuracy_curve.png"
    fig.savefig(acc_path, dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(epochs, train_losses, marker="o", color="tab:blue", label="train loss")
    ax.plot(epochs, test_losses, marker="s", color="tab:orange", label="test loss")
    ax.set_xlabel("epoch")
    ax.set_ylabel("cross entropy")
    ax.grid(alpha=0.3)
    ax.set_title("Fashion-MNIST / Inception-v3 fine-tune: loss")
    ax.legend()
    fig.tight_layout()
    loss_path = outdir / "loss_curve.png"
    fig.savefig(loss_path, dpi=160)
    plt.close(fig)
    return [acc_path, loss_path]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ratio", type=float, default=0.01,
                   help="训练集/测试集的采样比例，默认 0.01（即原代码的 1/100）")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=16, help="显存不足可改为 8")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--head-only", action="store_true",
                   help="只训练 fc（冻结主干与 BN 统计），小样本推荐")
    p.add_argument("--no-stratify", action="store_true", help="改用普通随机抽样")
    p.add_argument("--device", default="auto", help="auto / cpu / cuda")
    p.add_argument("--workers", type=int, default=0, help="Windows 下建议保持 0")
    p.add_argument("--summary", action="store_true", help="打印模型结构（需 torchsummary）")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    assert 0 < args.ratio <= 1, "--ratio 必须落在 (0, 1]"

    set_seed(args.seed)
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto"
        else args.device
    )

    transform = build_transform()
    train_full = datasets.FashionMNIST(DATA_DIR, train=True, download=True, transform=transform)
    test_full = datasets.FashionMNIST(DATA_DIR, train=False, download=True, transform=transform)

    make_subset = random_subset if args.no_stratify else stratified_subset
    train_set = make_subset(train_full, args.ratio, args.seed)
    test_set = make_subset(test_full, args.ratio, args.seed + 1)

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.workers,
                     pin_memory=(device.type == "cuda"))
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, shuffle=True, generator=gen, **loader_kw)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kw)

    model = build_model(args.head_only, device)
    optimizer = torch.optim.Adam(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr
    )
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"device={device}  weights=Inception_V3_Weights.DEFAULT")
    print(f"train={len(train_set)}  test={len(test_set)}  ratio={args.ratio}")
    print(f"mode={'head-only (frozen backbone)' if args.head_only else 'full fine-tune'}"
          f"  trainable_params={n_trainable:,}")

    if args.summary:
        try:
            from torchsummary import summary
            summary(model, input_size=(3, 299, 299), device=str(device))
        except Exception:
            print("torchsummary 不可用或不支持该模型，跳过结构打印")

    accs, train_losses, test_losses = [], [], []
    best_acc = 0.0
    for epoch in range(args.epochs):
        set_train_mode(model, args.head_only)
        train_loss_sum = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            output = model(x)
            logits = main_logits(output)
            loss = F.cross_entropy(logits, y)
            aux = getattr(output, "aux_logits", None)
            if aux is not None:
                loss = loss + AUX_LOSS_WEIGHT * F.cross_entropy(aux, y)
            loss.backward()
            optimizer.step()

            train_loss_sum += F.cross_entropy(
                logits.detach(), y, reduction="sum"
            ).item()

        model.eval()
        correct, test_loss_sum = 0, 0.0
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                logits = main_logits(model(x))
                test_loss_sum += F.cross_entropy(logits, y, reduction="sum").item()
                correct += (logits.argmax(1) == y).sum().item()

        n_train, n_test = len(train_loader.dataset), len(test_loader.dataset)
        train_loss = train_loss_sum / n_train
        test_loss = test_loss_sum / n_test
        acc = correct / n_test
        accs.append(acc)
        train_losses.append(train_loss)
        test_losses.append(test_loss)

        improved = acc > best_acc
        if improved:
            best_acc = acc
            torch.save(
                {"model": model.state_dict(), "epoch": epoch, "acc": acc,
                 "head_only": args.head_only, "ratio": args.ratio},
                ROOT / "best_inception_fmnist.pth",
            )
        print(f"epoch {epoch:02d}: train_loss={train_loss:.4f} "
              f"test_loss={test_loss:.4f} acc={acc:.4f}{'  *' if improved else ''}")

    print(f"best acc={best_acc:.4f}")
    print(f"accs={[round(a, 4) for a in accs]}")
    print(f"train_losses={[round(l, 4) for l in train_losses]}")
    print(f"test_losses={[round(l, 4) for l in test_losses]}")
    for p in maybe_plot(accs, train_losses, test_losses, ROOT):
        print(f"saved figure: {p}")


if __name__ == "__main__":
    main()
