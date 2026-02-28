import torch
import numpy as np
import os
import matplotlib.pyplot as plt
from wgan_ecg_model import WGAN_ECG


# Training parameters
BATCH_SIZE = 32
EPOCHS = 10
N_CRITIC = 5
SIGNAL_LENGTH = 1250


def load_data():
    train = np.load("data/train.npy")
    return torch.tensor(train, dtype=torch.float32)


def save_sample(generator, epoch, device):
    os.makedirs("generated_ecg_samples", exist_ok=True)

    noise = torch.randn(1, 100).to(device)
    fake = generator(noise).detach().cpu().numpy()[0]

    plt.figure()
    plt.plot(fake)
    plt.title(f"Generated ECG - Epoch {epoch}")
    plt.savefig(f"generated_ecg_samples/ecg_epoch_{epoch}.png")
    plt.close()


def train():
    data = load_data()
    dataset = torch.utils.data.TensorDataset(data)
    loader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = WGAN_ECG(signal_length=SIGNAL_LENGTH)
    device = model.device

    for epoch in range(EPOCHS):
        for i, (real_batch,) in enumerate(loader):
            real_batch = real_batch.to(device)

            # Train critic
            for _ in range(N_CRITIC):
                noise = model.generate_noise(real_batch.size(0))
                fake_batch = model.generator(noise)

                real_score = model.critic(real_batch)
                fake_score = model.critic(fake_batch.detach())

                gp = model.gradient_penalty(real_batch, fake_batch.detach())

                critic_loss = (
                    fake_score.mean() - real_score.mean()
                    + model.lambda_gp * gp
                )

                model.c_optimizer.zero_grad()
                critic_loss.backward()
                model.c_optimizer.step()

            # Train generator
            noise = model.generate_noise(real_batch.size(0))
            fake_batch = model.generator(noise)
            gen_loss = -model.critic(fake_batch).mean()

            model.g_optimizer.zero_grad()
            gen_loss.backward()
            model.g_optimizer.step()

        print(f"Epoch [{epoch+1}/{EPOCHS}] "
              f"Critic Loss: {critic_loss.item():.4f} "
              f"Gen Loss: {gen_loss.item():.4f}")

        # Save sample every 5 epochs
        if (epoch + 1) % 5 == 0:
            save_sample(model.generator, epoch + 1, device)

    # Save final model
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.generator.state_dict(), "checkpoints/generator_final.pt")
    print("Training complete. Model saved.")


if __name__ == "__main__":
    train()
