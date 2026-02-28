import torch
import torch.nn as nn
from ecg_generator import ECGGenerator
from ecg_critic import ECGCritic


class WGAN_ECG:
    def __init__(self, noise_dim=100, signal_length=1250, lr=1e-4, lambda_gp=10):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.generator = ECGGenerator(noise_dim, signal_length).to(self.device)
        self.critic = ECGCritic(signal_length).to(self.device)

        self.noise_dim = noise_dim
        self.lambda_gp = lambda_gp

        self.g_optimizer = torch.optim.Adam(
            self.generator.parameters(),
            lr=lr,
            betas=(0.5, 0.9)
        )

        self.c_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=lr,
            betas=(0.5, 0.9)
        )

    def generate_noise(self, batch_size):
        return torch.randn(batch_size, self.noise_dim).to(self.device)

    def gradient_penalty(self, real, fake):
        batch_size = real.size(0)

        alpha = torch.rand(batch_size, 1).to(self.device)
        alpha = alpha.expand_as(real)

        interpolated = alpha * real + (1 - alpha) * fake
        interpolated.requires_grad_(True)

        critic_score = self.critic(interpolated)

        gradients = torch.autograd.grad(
            outputs=critic_score,
            inputs=interpolated,
            grad_outputs=torch.ones_like(critic_score),
            create_graph=True,
            retain_graph=True,
        )[0]

        gradients = gradients.view(batch_size, -1)
        gradient_norm = gradients.norm(2, dim=1)

        gp = ((gradient_norm - 1) ** 2).mean()
        return gp
