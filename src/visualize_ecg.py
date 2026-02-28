import torch
import numpy as np
import matplotlib.pyplot as plt
from ecg_generator import ECGGenerator


def load_real_sample():
    data = np.load("data/test.npy")
    return data[0]


def load_fake_sample():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    generator = ECGGenerator()
    generator.load_state_dict(torch.load("checkpoints/generator_final.pt", map_location=device))
    generator.to(device)
    generator.eval()

    noise = torch.randn(1, 100).to(device)
    fake = generator(noise).detach().cpu().numpy()[0]
    return fake


def main():
    real = load_real_sample()
    fake = load_fake_sample()

    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(real)
    plt.title("Real ECG")

    plt.subplot(1, 2, 2)
    plt.plot(fake)
    plt.title("Synthetic ECG")

    plt.savefig("figures/real_vs_fake.png")
    plt.show()


if __name__ == "__main__":
    main()
