from fastapi import FastAPI
from inference_ecg import ECGInference



app = FastAPI()
model = ECGInference()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/generate_ecg")
def generate_ecg(n_samples: int = 1):
    samples = model.generate_ecg(n_samples=n_samples)
    return {"samples": samples.tolist()}
