"""
Face Mask Detection CNN Architectures.
Provides both a custom lightweight CNN (ideal for ultra-fast CPU inference)
and a MobileNetV2-based transfer learning model for maximum accuracy.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class MaskDetectorCNN(nn.Module):
    """
    Lightweight, high-accuracy Convolutional Neural Network designed for 
    real-time face mask classification (128x128 input).
    """
    def __init__(self, num_classes=2, dropout_rate=0.4):
        super(MaskDetectorCNN, self).__init__()
        
        # Block 1: 128x128x3 -> 64x64x32
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Block 2: 64x64x32 -> 32x32x64
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Block 3: 32x32x64 -> 16x16x128
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Block 4: 16x16x128 -> 8x8x256
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.classifier(x)
        return x


def get_model(arch="custom", num_classes=2, pretrained=True):
    """
    Factory function to retrieve either the lightweight custom CNN
    or a fine-tuned MobileNetV2.
    """
    if arch == "mobilenet":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        # Replace classifier head
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(128, num_classes)
        )
        return model
    else:
        return MaskDetectorCNN(num_classes=num_classes)
