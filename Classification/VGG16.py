import torch
import torch.nn as nn
from torchinfo import summary
from torchvision import models

model = models.mobilenet_v3_small(weights='DEFAULT')
print(summary(model, input_size=(1, 3, 224, 224)))

class MobilenetV3Small(nn.Module):
    def __init__(self):
        super(MobilenetV3Small, self).__init__()
        self.Conv2dNormActivation = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual1 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual2 = nn.Sequential(
            nn.Conv2d(16, 24, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual3 = nn.Sequential(
            nn.Conv2d(24, 24, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual4 = nn.Sequential(
            nn.Conv2d(24, 40, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual5 = nn.Sequential(
            nn.Conv2d(40, 40, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual6 = nn.Sequential(
            nn.Conv2d(40, 40, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual7 = nn.Sequential(
            nn.Conv2d(40, 48, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual8 = nn.Sequential(
            nn.Conv2d(48, 48, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual9 = nn.Sequential(
            nn.Conv2d(48, 96, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual10 = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.InvertedResidual11 = nn.Sequential(
            nn.Conv2d(96, 96, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.Conv2dNormActivation1 = nn.Sequential(
            nn.Conv2d(in_channels=96, out_channels=576, kernel_size=2, padding=1),
            nn.BatchNorm2d(),
            nn.Hardswish()
        )

        self.AdaptiveAvgPool2d = nn.Sequential(
            nn.AdaptiveAvgPool2d(1)
        )

        self.Sequential = nn.Sequential(
            nn.Flatten(),
            nn.Linear(576, 1024),
            nn.Hardswish(),
            nn.Dropout(),
            nn.Linear(1024, 100)
        )

model = MobilenetV3Small()
print(summary(model, input_size=(1, 3, 224, 224)))