import torch
import torch.nn as nn


class ECGCritic(nn.Module):
    def __init__(self, input_length=1250):
        super(ECGCritic, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(input_length, 1024),
            nn.LeakyReLU(0.2),

            nn.Linear(1024, 512),
            nn.LeakyReLU(0.2),

            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),

            nn.Linear(256, 1)  # no sigmoid for WGAN
        )

    def forward(self, x):
        return self.model(x)
