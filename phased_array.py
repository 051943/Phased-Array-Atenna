import streamlit as st
import numpy as np
import plotly.graph_objects as go
from scipy.signal.windows import chebwin

# --- 页面配置 ---
st.set_page_config(page_title="1D Phased Array Designer", layout="wide")
st.title("🚀 1D Phased Array System Synthesis")

# --- 侧边栏：设计约束 ---
st.sidebar.header("🎯 Design Specs")
n_elements = st.sidebar.slider("Element Numbers (N)", 4, 128, 16)
freq_ghz = st.sidebar.number_input("Center Frequency (GHz)", 1.0, 100.0, 28.0)  # 5G 毫米波频段
scan_angle = st.sidebar.slider("Scan Angle (Degrees)", 0, 180, 90)

st.sidebar.header("📐Array Geometry")
d_lambda = st.sidebar.slider("The difference between elements (d/λ)", 0.1, 1.0, 0.5)

st.sidebar.header("📉 SLL Control")
taper_type = st.sidebar.selectbox("Current Distribution", ["Uniform", "Dolph-Chebyshev", "Taylor"])
sll_limit = st.sidebar.slider("Sidelobe Constraints (dB)", 10, 60, 30)

st.sidebar.header("📡 Element Type")
elem_choice = st.sidebar.radio("Element Type", ["Isotropic", "Dipole (Vertical)", "Microstrip Patch"])

# --- 核心计算逻辑 ---
lam = 300 / freq_ghz
k = 2 * np.pi / lam
d = d_lambda * lam
theta = np.linspace(0, 2 * np.pi, 1000)

# 1. 计算幅度加权 (Weights)
if taper_type == "Uniform":
    weights = np.ones(n_elements)
elif taper_type == "Dolph-Chebyshev":
    # at 参数代表主瓣比旁瓣高出多少 dB
    weights = chebwin(n_elements, at=sll_limit)
else:  # 简化版 Taylor
    weights = np.blackman(n_elements)

# 2. 计算相位差 (Phase Shift)
# 使得在 theta_s 方向相位补偿为 0: psi = k*d*cos(theta) + beta
beta = -k * d * np.cos(np.radians(scan_angle))

# 3. 计算单元因子 (Element Factor - EF)
if elem_choice == "Isotropic":
    ef = np.ones_like(theta)
elif elem_choice == "Dipole (Vertical)":
    ef = np.abs(np.sin(theta))
else:  # 微带贴片天线近似模型
    ef = np.abs(np.cos(theta)) * (np.sin(theta) > 0)  # 仅半空间辐射

# 4. 合成阵列因子 (Array Factor - AF)
psi = k * d * np.cos(theta) + beta
af = np.zeros_like(theta, dtype=complex)
for n in range(n_elements):
    af += weights[n] * np.exp(1j * n * psi)

# 5. 总场强与归一化
total_field = ef * np.abs(af)
total_db = 20 * np.log10(total_field / np.max(total_field) + 1e-6)
plot_limit = -40
db_plot = np.maximum(total_db, plot_limit)

# --- 结果可视化 ---
col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("📋 Performance")
    # 估计方向性增益
    directivity = 10 * np.log10(np.sum(weights) ** 2 / np.sum(weights ** 2))
    st.metric("Array Directivity)", f"{directivity:.2f} dB")
    st.metric("Phase Shift (Beta)", f"{np.degrees(beta):.2f}°")

    st.write("**Element Current Distribution (Amplitude Weights):**")
    st.bar_chart(weights)

with col2:
    tab1, tab2 = st.tabs(["Polar Plot", "Rectangular Plot"])

    with tab1:
        fig_polar = go.Figure()
        fig_polar.add_trace(go.Scatterpolar(
            r=db_plot - plot_limit,
            theta=np.degrees(theta),
            fill='toself',
            name="Synthesis Pattern",
            line_color='royalblue'
        ))
        fig_polar.update_layout(
            polar=dict(
                angularaxis=dict(rotation=90, direction="clockwise"),
                radialaxis=dict(range=[0, 40], ticktext=['-40dB', '-20dB', '0dB'], tickvals=[0, 20, 40])
            )
        )
        st.plotly_chart(fig_polar, use_container_width=True)

    with tab2:
        fig_rect = go.Figure()
        fig_rect.add_trace(go.Scatter(x=np.degrees(theta), y=total_db, name="Pattern (dB)"))
        fig_rect.add_hline(y=-sll_limit, line_dash="dash", line_color="red", annotation_text="SLL Limit")
        fig_rect.update_layout(xaxis_title="Angle (Deg)", yaxis_title="Gain (dB)", yaxis=dict(range=[-50, 5]))
        st.plotly_chart(fig_rect, use_container_width=True)