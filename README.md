# 🚗 Embedded Machine Learning for PID-based Adaptive Cruise Control
## TinyML + Classical Control for Real-Time Motor Regulation
This repository implements a lightweight machine-learning–based controller designed to replace or enhance classical PID control in an Adaptive Cruise Control (ACC) setting.
The project includes dataset preprocessing, neural network training, quantization to TensorFlow Lite, and deployment on a Raspberry Pi for real-time inference.
## 📁 Repository Structure
```
├── Dataset.csv                     # Collected dataset (inputs + target control signal)
├── PID code.py                     # Classical PID controller implementation (baseline)
├── linear_model.pkl                # Baseline Linear Regression model
├── scaler.pkl                      # Scaler for preprocessing (Standard/MinMax)
├── tflite_predictions.png          # TFLite model prediction comparison plot
├── tiny_model.keras                # Trained Tiny Neural Network model (Keras)
├── tiny_model_quant.tflite         # Quantized model for deployment (TensorFlow Lite)
├── train_and_convert_tinyNN.ipynb  # Training + conversion notebook
├── ml_controller_pi.py             # Raspberry Pi inference script
└── training_history.png            # Loss curves for training & validation
```
## 🧠 Project Overview
Adaptive Cruise Control typically relies on PID-based motor speed regulation.
This project explores using a Tiny Neural Network (TinyML) as a drop-in replacement for the PID loop.
## 🔍 Key Objectives
```
Train a compact neural network on real control data
Match or outperform a PID controller
Convert the NN model into a ultra-light, fast TensorFlow Lite model
Run real-time inference on Raspberry Pi or small embedded devices
```
## ✔️ Features

### 🚀 TinyML Neural Network Controller trained on motor response data
### ⚙️ Classical PID Baseline for comparison
### 📉 Training visualizations & prediction plots
### 🧪 Included dataset (Dataset.csv) with proper scaling
### 💾 Lightweight quantized .tflite model for embedded inference
### 👾 Ready-to-run Raspberry Pi control script (ml_controller_pi.py)

## 📘 Training & Conversion Workflow
### Use the notebook:
```
train_and_convert_tinyNN.ipynb

```
### It performs:
```
Load dataset
Apply scaling (scaler.pkl)
Train a tiny fully-connected neural network
Save:
tiny_model.keras
tiny_model_quant.tflite (8-bit TFLite)
Generate plots:
training_history.png
tflite_predictions.png
```

## 🖥️ Deployment on Raspberry Pi

To run the TinyML controller on Raspberry Pi:
### 1. Install dependencies
```
pip install numpy tensorflow tflite-runtime RPi.GPIO

```
### 2. Run the controller
```
python3 ml_controller_pi.py

```
### The script:
```
Loads the quantized .tflite model
Reads real-time sensor data
Produces PWM control outputs
Operates in a tight inference loop
```
## 🔬 Models Included
```
| Model Type             | File                      | Purpose                      |
| ---------------------- | ------------------------- | ---------------------------- |
| Neural Network (Keras) | `tiny_model.keras`        | Trainable full NN            |
| Quantized TFLite NN    | `tiny_model_quant.tflite` | Deployment-ready model       |
| Linear Model           | `linear_model.pkl`        | Classical baseline           |
| PID Controller         | `PID code.py`             | Traditional control baseline |
```
## 📂 Dataset
The dataset (Dataset.csv) contains sensor values and target motor control outputs.
Scaling is applied using the saved scaler.pkl to ensure consistent inference.
## 📊 Visualizations
```
training_history.png – Loss vs Epochs
tflite_predictions.png – TFLite predictions vs ground truth
```
## 📝 How to Retrain
```
jupyter notebook train_and_convert_tinyNN.ipynb

```
### Modify:
```
Model size
Activation functions
Learning rate
Input/output mapping
```

## 📬 Contact
Feel free to open issues or suggestions.
If this repository helps your work, consider starring ⭐ it!

