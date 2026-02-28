import torch
import torch.nn as nn


class ECGGenerator(nn.Module):
    def __init__(self, noise_dim=100, output_length=1250):
        super(ECGGenerator, self).__init__()

        self.model = nn.Sequential(
            nn.Linear(noise_dim, 256),
            nn.ReLU(),

            nn.Linear(256, 512),
            nn.ReLU(),

            nn.Linear(512, 1024),
            nn.ReLU(),

            nn.Linear(1024, output_length),
            nn.Tanh()  # output in range [-1,1]
        )

    def forward(self, z):
        return self.model(z)
