# Ei käytössä, siirsin omaan tiedostoon
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
url2 = "https://raw.githubusercontent.com/mhaapea/streamlit_harjoitus/main/Acceleration.csv"

def tehospektri(acc_x='Linear Acceleration x (m/s^2)',time_col = 'Time (s)'):
    df = pd.read_csv(url2, sep=",")
    signal = df[acc_x]
    t = df[time_col]
    N = len(signal)
    dt = np.max(t)/N
    X = np.fft.rfft(signal)
    P = np.abs(X / N)**2
    if N % 2 == 0:
        P[1:-1] *= 2
    else:
        P[1:] *= 2
    f = np.fft.rfftfreq(N, d=dt)
    return f, P


f, P = tehospektri()
fig, ax = plt.subplots()
ax.plot(f, P)
ax.set_xlabel("Hz")
ax.set_ylabel("Acceleration")

st.pyplot(fig)