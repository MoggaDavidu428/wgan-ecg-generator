from inference_ecg import ECGInference

model = ECGInference()
samples = model.generate_ecg(n_samples=3)

print("Generated ECG shape:", samples.shape)
