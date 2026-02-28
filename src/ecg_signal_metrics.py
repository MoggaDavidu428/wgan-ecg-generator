import numpy as np


def compute_basic_stats(real, fake):
    stats = {
        "real_mean": np.mean(real),
        "fake_mean": np.mean(fake),
        "real_std": np.std(real),
        "fake_std": np.std(fake),
    }
    return stats


def main():
    real = np.load("data/test.npy")[0]
    fake = np.load("generated_ecg_samples/ecg_epoch_10.png", allow_pickle=True)

    print("Basic Signal Statistics:")
    print(compute_basic_stats(real, fake))


if __name__ == "__main__":
    main()
