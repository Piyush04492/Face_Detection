"""
Model Evaluation Script.
Computes accuracy, precision, recall, F1 score, confusion matrix,
and outputs classification report and visualization heatmap.
"""

import os
import sys
import argparse
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.architecture import get_model


def evaluate(model_path="models/mask_detector.pth",
             data_dir="dataset",
             output_path="outputs/confusion_matrix.png"):

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Evaluating on device: {device}")

    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint.get("class_names", ["with_mask", "without_mask"])
    arch = checkpoint.get("arch", "custom")

    model = get_model(arch=arch, num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    dataset = datasets.ImageFolder(root=data_dir, transform=val_transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False)

    y_true = []
    y_pred = []

    print(f"[*] Running inference on {len(dataset)} evaluation samples...")
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)

            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    print("\n" + "=" * 55)
    print("CLASSIFICATION REPORT")
    print("=" * 55)
    report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print(report)

    cm = confusion_matrix(y_true, y_pred)
    print("=" * 55)
    print("CONFUSION MATRIX:")
    print(cm)
    print("=" * 55)

    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Face Mask Detection - Confusion Matrix", fontsize=12, fontweight="bold")
    plt.colorbar()

    tick_marks = np.arange(len(class_names))
    display_names = ["With Mask", "Without Mask"]
    plt.xticks(tick_marks, display_names, fontsize=10)
    plt.yticks(tick_marks, display_names, fontsize=10)

    # Add count text in cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], "d"),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=14, fontweight="bold")

    plt.ylabel("Ground Truth", fontsize=11)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[✓] Confusion matrix plot saved to: {os.path.abspath(output_path)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate face mask detector.")
    parser.add_argument("--model-path", type=str, default="models/mask_detector.pth")
    parser.add_argument("--data-dir", type=str, default="dataset")
    parser.add_argument("--output-path", type=str, default="outputs/confusion_matrix.png")
    args = parser.parse_args()

    evaluate(args.model_path, args.data_dir, args.output_path)
