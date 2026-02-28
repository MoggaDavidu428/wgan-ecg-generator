import numpy as np
import os
from ecg_data_loader import load_dummy_ecg


def split_data(data, train_ratio=0.7, val_ratio=0.15):
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = data[:train_end]
    val = data[train_end:val_end]
    test = data[val_end:]

    return train, val, test


def normalize(data):
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True) + 1e-8
    return (data - mean) / std


def main():
    print("Loading ECG data...")
    ecg_data = load_dummy_ecg(num_samples=2000, length=1250)

    print("Normalizing...")
    ecg_data = normalize(ecg_data)

    print("Splitting dataset...")
    train, val, test = split_data(ecg_data)

    os.makedirs("data", exist_ok=True)

    np.save("data/train.npy", train)
    np.save("data/val.npy", val)
    np.save("data/test.npy", test)

    print("Saved datasets:")
    print("Train:", train.shape)
    print("Val:", val.shape)
    print("Test:", test.shape)


if __name__ == "__main__":
    main()
