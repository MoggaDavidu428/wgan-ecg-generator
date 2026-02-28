import streamlit as st
import matplotlib.pyplot as plt
from inference_ecg import ECGInference

st.title("Synthetic ECG Generator (WGAN)")

n_samples = st.slider("Number of ECG samples", 1, 5, 1)

if st.button("Generate ECG"):
    model = ECGInference()
    samples = model.generate_ecg(n_samples=n_samples)

    for i in range(n_samples):
        fig, ax = plt.subplots()
        ax.plot(samples[i])
        ax.set_title(f"Synthetic ECG #{i+1}")
        st.pyplot(fig)
