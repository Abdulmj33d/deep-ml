# --- cell 1 ---
import torch, torch.nn as nn

def build_model() -> nn.Module:
    """
    Return a tiny nn.Module for MNIST classification (10 classes).
    IMPORTANT: If total trainable params > 2048, final accuracy will be set to 0.
    Tip: Consider very small convs, global average pooling, and tiny linear head.
    """
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1, bias= False)
            self.norm1 = nn.BatchNorm2d(8)
            self.maxpool1 = nn.MaxPool2d(2)

            self.conv2 = nn.Conv2d(8, 8, kernel_size=3, padding=1, bias= False)
            self.norm2 = nn.BatchNorm2d(8)
            self.maxpool2 = nn.MaxPool2d(2)

            self.conv3 = nn.Conv2d(8, 16, kernel_size=3, padding=2, dilation=2, bias= False)
            self.norm3 = nn.BatchNorm2d(16)
            self.gap = nn.AdaptiveMaxPool2d((1, 1))
            self.fc = nn.Linear(16, 10)
            self.act = nn.LeakyReLU()

        def forward(self, x):
            x = self.act(self.norm1(self.conv1(x)))
            x = self.maxpool1(x)

            x = self.act(self.norm2(self.conv2(x)))
            x = self.maxpool2(x)

            x = self.act(self.norm3(self.conv3(x)))

            x = self.gap(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)
            return x

    return TinyNet()