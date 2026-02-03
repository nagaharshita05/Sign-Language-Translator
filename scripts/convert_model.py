# convert_model.py
from tensorflow.keras.models import load_model, save_model
import tensorflow as tf

# Path to your old model
old_model_path = "../models/sign_lstm.h5"
# Path to save the new model
new_model_path = "../models/sign_lstm_tf2_13.h5"

# Load the old model using legacy support
model = load_model(old_model_path, compile=False)

# Re-save it in the current TensorFlow/Keras format
save_model(model, new_model_path)

print(f"Model converted and saved at {new_model_path}")
