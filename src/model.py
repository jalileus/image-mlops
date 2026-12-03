"""
Создание и адаптация архитектуры ResNet18 под изображения CIFAR-10 (32x32) на заданное количество классов
"""

import torch.nn as nn
from torchvision.models import resnet18


def build_model(num_classes=10):
    model = resnet18(
        weights=None
    )  # Инициализация ResNet18 без предобученных весов ImageNet

    model.conv1 = nn.Conv2d(
        in_channels=3,
        out_channels=64,
        kernel_size=3,  # ядро размером 7x7 -> 3x3
        stride=1,
        padding=1,
        bias=False,
    )
    model.maxpool = nn.Identity() # Удаление слоя max pooling для сохранения пространственной информации для изображений (32 x 32)

    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, num_classes) # 10 классов 

    return model

# Cмоук-тест
if __name__ == "__main__":

    import torch

    model = build_model(num_classes=10)
    sample_images = torch.randn(4, 3, 32, 32)
    predictions = model(sample_images)

    print("Model:", model.__class__.__name__)
    print("Input shape:", sample_images.shape)
    print("Output shape:", predictions.shape)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
