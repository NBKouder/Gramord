import torch
import torch.nn as nn

class GramordNet(nn.Module):
    def __init__(self, input_dim=3226):
        super(GramordNet, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            # nn.Sigmoid()  # 输出 0-1 之间的概率
        )

    def forward(self, x):
        return self.net(x)