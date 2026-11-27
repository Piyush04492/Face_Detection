"""
CNN Model Training Script for Face Mask Detection.
Trains the CNN model on the dataset, evaluates on validation split,
and saves the best checkpoint and learning curves.
"""

import os
import sys
import argparse
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# Ensure root directory is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.architecture import get_model


class CustomDatasetWrapper(torch.utils.data.Dataset):
    """Wraps a subset to apply specific transforms dynamically."""
    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __getitem__(self, index):
        x, y = self.subset[index]
        if self.transform:
            x = self.transform(x)
        return x, y

    def __len__(self):
        return len(self.subset)


def train_model(data_dir="dataset",
                arch="custom",
                epochs=15,
                batch_size=32,
                lr=1e-3,
                val_split=0.2,
                save_path="models/mask_detector.pth",
                plot_path="outputs/training_curves.png"):

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training on device: {device}")

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Dataset loading
    base_dataset = datasets.ImageFolder(root=data_dir)
    class_names = base_dataset.classes
    class_to_idx = base_dataset.class_to_idx
    print(f"[*] Found {len(base_dataset)} images across classes: {class_to_idx}")

    val_len = int(len(base_dataset) * val_split)
    train_len = len(base_dataset) - val_len

    generator = torch.Generator().manual_seed(42)
    train_sub, val_sub = random_split(base_dataset, [train_len, val_len], generator=generator)

    train_dataset = CustomDatasetWrapper(train_sub, transform=train_transform)
    val_dataset = CustomDatasetWrapper(val_sub, transform=val_transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # Initialize model
    model = get_model(arch=arch, num_classes=len(class_names), pretrained=True)
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": []
    }

    best_val_acc = 0.0
    start_time = time.time()

    print("=" * 65)
    print(f"{'Epoch':^7} | {'Train Loss':^12} | {'Train Acc (%)':^14} | {'Val Loss':^10} | {'Val Acc (%)':^12}")
    print("=" * 65)

    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        scheduler.step()

        epoch_train_loss = running_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100.0

        # Validation Phase
        model.eval()
        val_running_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                correct_val += (preds == labels).sum().item()
                total_val += labels.size(0)

        epoch_val_loss = val_running_loss / total_val
        epoch_val_acc = (correct_val / total_val) * 100.0

        history["train_loss"].append(epoch_train_loss)
        history["train_acc"].append(epoch_train_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_acc"].append(epoch_val_acc)

        print(f"{epoch:^7d} | {epoch_train_loss:^12.4f} | {epoch_train_acc:^14.2f} | {epoch_val_loss:^10.4f} | {epoch_val_acc:^12.2f}")

        # Save best model
        if epoch_val_acc >= best_val_acc:
            best_val_acc = epoch_val_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "class_to_idx": class_to_idx,
                "arch": arch,
                "best_val_acc": best_val_acc,
                "epoch": epoch
            }, save_path)

    elapsed = time.time() - start_time
    print("=" * 65)
    print(f"[✓] Training finished in {elapsed:.2f}s | Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"[✓] Best checkpoint saved to: {os.path.abspath(save_path)}")

    # Plot training curves
    plt.figure(figsize=(12, 5))

    # Loss curve
    plt.subplot(1, 2, 1)
    plt.plot(range(1, epochs + 1), history["train_loss"], label="Train Loss", marker="o", color="#1f77b4")
    plt.plot(range(1, epochs + 1), history["val_loss"], label="Val Loss", marker="s", color="#ff7f0e")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training & Validation Loss")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    # Accuracy curve
    plt.subplot(1, 2, 2)
    plt.plot(range(1, epochs + 1), history["train_acc"], label="Train Acc", marker="o", color="#2ca02c")
    plt.plot(range(1, epochs + 1), history["val_acc"], label="Val Acc", marker="s", color="#d62728")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Training & Validation Accuracy")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()

    plt.tight_layout()
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"[✓] Training curves saved to: {os.path.abspath(plot_path)}")

    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train face mask detector CNN.")
    parser.add_argument("--data-dir", type=str, default="dataset", help="Dataset directory")
    parser.add_argument("--arch", type=str, default="custom", choices=["custom", "mobilenet"],
                        help="Model architecture: 'custom' or 'mobilenet'")
    parser.add_argument("--epochs", type=int, default=12, help="Number of epochs (default 12)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default 32)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default 0.001)")
    parser.add_argument("--save-path", type=str, default="models/mask_detector.pth", help="Checkpoint save path")
    args = parser.parse_args()

    train_model(data_dir=args.data_dir,
                arch=args.arch,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                save_path=args.save_path)
