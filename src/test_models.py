import torch
from ecg_generator import ECGGenerator
from ecg_critic import ECGCritic

noise_dim = 100
signal_length = 1250
batch_size = 8

# Create models
G = ECGGenerator(noise_dim, signal_length)
C = ECGCritic(signal_length)

# Generate noise
z = torch.randn(batch_size, noise_dim)

# Generate fake ECG
fake_ecg = G(z)
print("Fake ECG shape:", fake_ecg.shape)

# Critic score
score = C(fake_ecg)
print("Critic output shape:", score.shape)
