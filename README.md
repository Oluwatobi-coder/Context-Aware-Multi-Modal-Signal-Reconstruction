# Context-Aware Multi-Modal Signal Reconstruction System

[Explore the Live Multi-Modal Signal Reconstruction App 📡](https://context-aware-multi-modal-signal-reconstruction.streamlit.app/)

This project utilizes a **Context-Aware Dual-Path 1D-Convolutional Autoencoder** to fuse 3-channel sensor data (Radar, Sonar, and IR) with environmental data. The model effectively removes random noise and reconstructs signals back into their physical domain, achieving a **validation MSE of 0.0380**.


## 📌 Project Overview

Autonomous systems operating in non-stationary environments often suffer from sensor degradation due to rapidly shifting conditions like weather and terrain. This project addresses this reliability issue by developing a **multi-modal sensor fusion system**. By employing **Contextual Encoding**, the system allows the environment to dynamically condition the reconstruct the noisy signals into their cleaner versions.

## 🛠️ Technology Stack

* **Deep Learning:** TensorFlow/Keras
* **Language:** Python
* **Data Processing:** Pandas, NumPy, Scikit-Learn
* **Visualization:** Matplotlib, Seaborn
* **Web Framework:** Streamlit
* **Development Environment:** VS Code, Jupyter Notebook

## 🔳 Key Features

* **Dual-Path Architecture:** Decouples the processing of high-frequency temporal waveforms (1D-CNN branch) from environmental condition data (Dense branch).
* **Contextual Encoding:** Fuses signal features with a 256-dimensional environmental latent vector, enabling adaptive denoising based on real-time conditions.
* **Physical Domain Reconstruction:** Maps normalized inputs back to physical units.
* **Web Interface:** A live Streamlit app featuring real-time signal generation, adjustable noise sliders.

## 📂 Dataset

The system utilizes the **[Advanced Signal Processing Dataset](https://doi.org/10.34740/KAGGLE/DS/5761285)** (Kaggle).

* **Multi-Modal Inputs:** 3-channel time-series (Radar Strength, Sonar Distance, Infrared Temperature).
* **Contextual Data:** Weather (Categorical), Terrain (Categorical), Interference Level, Temperature, Humidity.
* **Window Size:** 60-second sliding window.
* **Noise Injection:** Gaussian noise (magnitude 0.2) superimposed for stress training.

## 📁 Repository Structure

<pre>
├── streamlit_app
│   ├── denoise.py                        
├── data_files
│   ├── environmental_conditions_test.csv  
│   ├── environmental_conditions_train.csv 
│   ├── environmental_conditions_validation.csv   
│   ├── sensor_readings_test.csv  
│   ├── sensor_readings_train.csv 
│   ├── sensor_readings_validation.csv          
├── model_assets
│   ├── signal_denoising_autoencoder_model.keras
│   ├── scalers.pkl                 
├── notebook
│   ├── signal_denoising.ipynb    
├── results
│   ├── training_convergence.png    
│   ├── reconstruction_plot.png     
├── LICENSE
├── README.md
└── requirements.txt
</pre>

## 🚀 Getting Started

Follow these steps to set up the project locally.

### Prerequisites

**Python 3.8+**

### 1. Clone the Repository

```bash
git clone https://github.com/Oluwatobi-coder/Context-Aware-Multi-Modal-Signal-Reconstruction.git
cd Context-Aware-Multi-Modal-Signal-Reconstruction.git

```

### 2. Install Dependencies

```bash
pip install -r requirements.txt

```

## 🧠 Model Training and Architecture

If you want to retrain the model or experiment with different architectures:

1. Open `signal_denoising.ipynb` in the `notebook` directory.
2. Run the cells to preprocess data, build the Dual-Path Autoencoder, and train the model.
3. The trained model will be saved as `signal_denoising_autoencoder_model.keras` and scalers as `scalers.pkl`.

**Note:** The model uses **Early Stopping** to prevent overfitting, typically converging around epoch 28 with a validation MSE of 0.0380.

## 🌐 Running the Streamlit App

To interact with the signal reconstruction tool locally:

1. Run the Streamlit command:
```bash
streamlit run ./streamlit_app/denoise.py

```

2. Use the sidebar to adjust environmental parameters (Weather, Terrain) and inject noise to observe how the system reconstructs the signals in real-time.

## 📊 Results

* **Convergence Analysis:** The training trajectory shows rapid alignment between training and validation loss, confirming the model has learned the underlying physics without overfitting.

<p align="center">
<img src="./results/training_convergence.png" width="80%" alt="Training Convergence" />
</p>

* **Reconstruction Fidelity:** Visual comparison of the noisy inputs vs. the reconstructed sensor outputs.

<p align="center">
<img src="./results/reconstruction_plot.png" width="80%" alt="Reconstruction Plot" />
</p>

## 🤝 Contributing

Contributions are welcome to expand the sensors or improve the architecture:

* Fork the repository.
* Create a new branch (`git checkout -b feature-branch`).
* Commit your changes.
* Push to the branch and open a Pull Request.

## 📚 References

**Emirhan Bulut.** (2024). Advanced Signal Processing Dataset from AI Sensors [Data set]. Kaggle. https://doi.org/10.34740/KAGGLE/DS/5761285

**Gao, F., Li, B., Chen, L., Wei, X., Shang, Z., & He, C.** (2020). Ultrasonic signal denoising based on autoencoder. Review of Scientific Instruments, 91(4), 045104. https://doi.org/10.1063/1.5136269

**Goodfellow, I., Bengio, Y., & Courville, A.** (2016). Deep learning. MIT Press. http://www.deeplearningbook.org

**Kingma, D. P., & Ba, J.** (2015). Adam: A method for stochastic optimization. Proceedings of the 3rd International Conference on Learning Representations (ICLR 2015). https://doi.org/10.48550/arXiv.1412.6980


**Liu, X., Zhou, Q., & Zhao, J.** (2019). Fault diagnosis of rotating machinery under noisy environment conditions based on a 1-D convolutional autoencoder and 1-D convolutional neural network. Sensors, 19(4), 972. https://doi.org/10.3390/s19040972

**Prechelt, L.** (1998). Early stopping — But when? In G. B. Orr & K.-R. Müller (Eds.), Neural networks: Tricks of the trade (pp. 55–69). Springer Berlin Heidelberg. https://doi.org/10.1007/3-540-49430-8_3

**Qian, H., Wang, M., Zhu, M., & Wang, H.** (2025). A Review of Multi-Sensor Fusion in Autonomous Driving. Sensors, 25(19), 6033. https://doi.org/10.3390/s25196033


## 📜 License

This project is licensed under the MIT License - see the `LICENSE` file for details.

If you find this implementation helpful, please ⭐ the repository!
