import torch
import numpy as np
from ecg_generator import ECGGenerator




class ECGInference:
    def __init__(self, model_path="checkpoints/generator_final.pt",
                 noise_dim=100, signal_length=1250):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.generator = ECGGenerator(noise_dim, signal_length).to(self.device)
        self.generator.load_state_dict(torch.load(model_path, map_location=self.device))
        self.generator.eval()

        self.noise_dim = noise_dim

    def generate_ecg(self, n_samples=1):
        noise = torch.randn(n_samples, self.noise_dim).to(self.device)
        with torch.no_grad():
            fake = self.generator(noise).cpu().numpy()
        return fake
