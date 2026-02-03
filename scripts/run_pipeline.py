# scripts/run_pipeline.py

import os
import subprocess

# Activate venv (already activated in terminal, so we can skip this)
print("✅ Virtual environment assumed to be active.")

# Step 1: Preprocess Videos
print("\n--- Step 1: Preprocessing Videos ---")
subprocess.run(["python", "preprocess_videos.py"], check=True)

# Step 2: Create Dataset
print("\n--- Step 2: Creating Dataset (X.npy, y.npy) ---")
subprocess.run(["python", "create_dataset.py"], check=True)

# Step 3: Train LSTM Model
print("\n--- Step 3: Training LSTM Model ---")
subprocess.run(["python", "train_model.py"], check=True)

# Step 4: Real-Time Prediction
print("\n--- Step 4: Launching Real-Time Prediction ---")
print("Press 'q' in the webcam window to exit.")
subprocess.run(["python", "predict_sentence.py"], check=True)
