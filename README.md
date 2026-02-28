# WGAN-Based Synthetic ECG Generator

A deep learning project that uses a Wasserstein GAN (WGAN-GP) to generate synthetic ECG signals for privacy-preserving cardiac AI and data augmentation.

## Overview
Electrocardiogram (ECG) data is essential for diagnosing cardiac conditions, but real patient data is limited and privacy-sensitive.  
This project builds a WGAN-based system to generate realistic synthetic ECG signals that:

- Preserve clinical waveform patterns
- Avoid copying real patient data
- Improve training of cardiac AI models

---

## Features
- ECG data preprocessing pipeline
- WGAN with gradient penalty (WGAN-GP)
- Synthetic ECG generation
- Real vs synthetic ECG comparison
- Streamlit visual interface
- FastAPI backend API

---

## Tech Stack
- Python
- PyTorch
- NumPy
- Matplotlib
- Streamlit
- FastAPI

---

## Project Structure
wgan-ecg-generator/
├── src/
│ ├── ecg_generator.py
│ ├── ecg_critic.py
│ ├── wgan_ecg_model.py
│ ├── train_wgan_ecg.py
│ ├── preprocess_ecg.py
│ ├── inference_ecg.py
│ ├── app_ecg_wgan.py
│ └── api_ecg_wgan.py
├── requirements.txt
└── README.md


---

## Installation

Clone the repository:

```bash
git clone https://github.com/navadeep20/wgan-ecg-generator.git
cd wgan-ecg-generator
Create virtual environment:

python -m venv venv
venv\Scripts\activate
Install dependencies:

pip install -r requirements.txt
Run Training
python src/preprocess_ecg.py
python src/train_wgan_ecg.py
Run Visual Demo (Streamlit)
streamlit run src/app_ecg_wgan.py
Open:

http://localhost:8501
Run API
uvicorn src.api_ecg_wgan:app
API Docs:

http://127.0.0.1:8000/docs
Output
Synthetic ECG signals

Trained WGAN generator

Visual comparison of real vs fake ECG

Use Cases
Medical AI data augmentation

Privacy-preserving ECG sharing

Cardiology training datasets

Wearable device testing

Author's
Batch-8, GAN For Images
B.Tech CSE (AI for Computational Intelligence)
