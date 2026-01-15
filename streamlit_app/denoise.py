# import necessary libraries
import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import matplotlib.pyplot as plt
import os

# disabling oneDNN optimizations for compatibility
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# setting up the page configuration
st.set_page_config(page_title="Context-Aware Multi-Modal Signal Reconstruction Framework", layout="wide", page_icon="📡")

# setting the model and scaler paths
MODEL_PATH = './model_assets/signal_denoising_autoencoder_model.keras'
SCALER_PATH = './model_assets/scalers.pkl'

# defining the window size (1 minute of data)
WINDOW_SIZE = 60

# loading the model and scalers and caching them
@st.cache_resource
def load_engineering_assets():
    model = tf.keras.models.load_model(MODEL_PATH)
    scalers = joblib.load(SCALER_PATH)
    return model, scalers

model, (s_scaler, e_num_scaler, e_cat_encoder) = load_engineering_assets()

# setting up the title and description
st.title("📡 Context-Aware Multi-Signal Reconstruction System")
st.markdown("""
This system implements the **fusion** of noisy sensor data with environmental condition data for a **60-second sliding window**. By utilizing **Contextual Encoding**,
the model learns to reconstruct clean signals despite the presence of non-stationary noise.
""")

# configuring the sidebar for environmental parameters
st.sidebar.header("Environmental Parameters")
# select boxes and sliders for the contextual data
weather = st.sidebar.selectbox("Weather Condition", ['Clear', 'Cloudy', 'Rain', 'Fog', 'Storm'])
terrain = st.sidebar.selectbox("Terrain Type", ['Urban', 'Rural', 'Mountainous', 'Desert', 'Forest'])
interference = st.sidebar.selectbox("Interference Level", ['Low', 'Moderate', 'High'])
temp = st.sidebar.slider("Temperature (°C)", -10.0, 50.0, 25.0)
humidity = st.sidebar.slider("Humidity (%)", 0.0, 100.0, 60.0)

# adding a button to allow for noise pattern input without parameter change
if st.sidebar.button("Inject New Noise Pattern"):
    force_noise_update = True
else:
    force_noise_update = False

# setting up the main container for signal reconstruction
col1, col2 = st.columns(2)

# setting up the input signal generation and plotting
with col1:
    st.subheader("Noisy System Multi-Signal Input")
    noise_mag = st.slider("Noise Factor", 0.0, 0.5, 0.13)
    

    
    # storing signal data in Session State to persist across interactions
    if 'clean_stream' not in st.session_state:
        t = np.linspace(0, 10, WINDOW_SIZE)
        radar = np.sin(t)
        sonar = np.cos(t) * 0.8
        ir = np.sin(t * 0.5) + 0.2
        st.session_state.clean_stream = np.stack([radar, sonar, ir], axis=1)

    # tracking last noise factor to detect changes
    if 'last_noise_mag' not in st.session_state:
        st.session_state.last_noise_mag = noise_mag

    # determining if noise needs to be updated
    should_update_noise = (
        'noisy_stream' not in st.session_state or 
        noise_mag != st.session_state.last_noise_mag or 
        force_noise_update
    )

    if should_update_noise:
        # adding noise into the signals in a random manner
        noise = np.random.normal(0, noise_mag, st.session_state.clean_stream.shape)
        st.session_state.noisy_stream = st.session_state.clean_stream + noise
        
        # updating the noise factor state
        st.session_state.last_noise_mag = noise_mag
        


    # plotting the noisy input signals using Session State data
    fig_in, ax_in = plt.subplots()
    ax_in.plot(st.session_state.noisy_stream[:,0], label='Radar (Noisy)', alpha=0.8)
    ax_in.plot(st.session_state.noisy_stream[:,1], label='Sonar (Noisy)', alpha=0.8)
    ax_in.plot(st.session_state.noisy_stream[:,2], label='Infrared temp (Noisy)', alpha=0.8)
    ax_in.set_title("Normalized Noisy Sensor Input (Radar/Sonar/Infrared)")
    ax_in.set_xlabel("Time Steps (s)")
    ax_in.set_ylabel("Amplitude")
    ax_in.set_ylim([-2, 2])
    ax_in.legend()
    st.pyplot(fig_in)

# setting up the output signal reconstruction and plotting
with col2:
    st.subheader("Denoised System Multi-Signal Output")
    st.write(" ")
    if st.button("Simulate Multi-Signal Reconstruction"):
        # creating the contextual vector
        env_num = e_num_scaler.transform([[temp, humidity]])
        env_cat = e_cat_encoder.transform([[weather, terrain, interference]])
        context_vector = np.hstack([env_num, env_cat])
        
        # normalizing the noisy input signal and reshaping for model input
        # Using the LOCKED session state signal
        model_input_sig = st.session_state.noisy_stream.reshape(1, WINDOW_SIZE, 3)
        
        # model prediction for denoised signal
        prediction_normalized = model.predict([model_input_sig, context_vector])
        
        # inverse transforming the cleaned output signal to physical domain
        clean_output = s_scaler.inverse_transform(prediction_normalized[0])
        
        # plotting the cleaned output signals
        fig_out, ax_out = plt.subplots()
        ax_out.plot(clean_output[:,0], label='Radar (Denoised)', color='tab:blue', linewidth=2)
        ax_out.plot(clean_output[:,1], label='Sonar (Denoised)', color='tab:orange', linewidth=2)
        ax_out.plot(clean_output[:,2], label='Infrared Temp (Denoised)', color='tab:green', linewidth=2)
        ax_out.set_title("Physical Domain Reconstruction: Multi-Sensor Output")
        ax_out.set_xlabel("Time Steps (s)")
        ax_out.set_ylabel("Radar Strength / Sonar Distance (m) / Temp (degC)")
        ax_out.legend()
        st.pyplot(fig_out)
        # displaying a success message after reconstruction
        st.toast("Signal Reconstruction Complete.", icon='✅')