import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# JUDUL
st.title("Simulasi Predator–Prey (Lotka–Volterra)")
st.write("Validasi Model dengan Data Riil")

# USER INPUT: DATASET
uploaded_file = st.file_uploader("Upload Dataset Predator–Prey (.csv)", type="csv")

if uploaded_file is None:
    st.stop()

data = pd.read_csv(uploaded_file)

time_data = data.iloc[:, 0].values
hare_data = data.iloc[:, 1].values / 1000
lynx_data = data.iloc[:, 2].values / 1000

# USER INPUT: PARAMETER MODEL
st.sidebar.header("Parameter Lotka–Volterra")

alpha = st.sidebar.slider("α (Pertumbuhan Mangsa)", 0.1, 3.0, 1.0)
beta  = st.sidebar.slider("β (Predasi)", 0.01, 1.0, 0.1)
gamma = st.sidebar.slider("γ (Kematian Predator)", 0.1, 3.0, 1.5)
delta = st.sidebar.slider("δ (Efisiensi Predator)", 0.01, 1.0, 0.075)

# MODEL LOTKA–VOLTERRA
def lotka_volterra(t, z, alpha, beta, delta, gamma):
    x, y = z
    dxdt = alpha * x - beta * x * y
    dydt = delta * x * y - gamma * y
    return [dxdt, dydt]

# SIMULASI
x0 = hare_data[0]
y0 = lynx_data[0]
initial_state = [x0, y0]

t_span = (time_data[0], time_data[-1])
t_eval = time_data

sol = solve_ivp(
    lotka_volterra,
    t_span,
    initial_state,
    args=(alpha, beta, delta, gamma),
    t_eval=t_eval
)

x_sim = sol.y[0]
y_sim = sol.y[1]

# OUTPUT 1: TIME SERIES OVERLAY
st.subheader("Time Series: Data Asli vs Simulasi")

fig1, ax1 = plt.subplots()
ax1.plot(time_data, hare_data, 'r--', label="Mangsa (Data Asli)")
ax1.plot(time_data, lynx_data, 'b--', label="Predator (Data Asli)")
ax1.plot(t_eval, x_sim, 'r', label="Mangsa (Simulasi)")
ax1.plot(t_eval, y_sim, 'b', label="Predator (Simulasi)")
ax1.set_xlabel("Waktu")
ax1.set_ylabel("Populasi")
ax1.legend()
ax1.grid(True)
st.pyplot(fig1)

# OUTPUT 2: PHASE PORTRAIT
st.subheader("Phase Portrait")

fig2, ax2 = plt.subplots()
ax2.plot(x_sim, y_sim)
ax2.set_xlabel("Mangsa (x)")
ax2.set_ylabel("Predator (y)")
ax2.grid(True)
st.pyplot(fig2)
