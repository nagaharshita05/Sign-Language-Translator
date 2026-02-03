# scripts/train_model.py

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from sklearn.model_selection import train_test_split
import os

# Load dataset
X = np.load("../X.npy")
y = np.load("../y.npy")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# LSTM model
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(30,63)))
model.add(LSTM(128))
model.add(Dense(64, activation='relu'))
model.add(Dense(y.shape[1], activation='softmax'))

model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train
model.fit(X_train, y_train, epochs=50, validation_data=(X_test, y_test))

# Save model
os.makedirs("../models", exist_ok=True)
model.save("../models/sign_lstm.h5")

print("✅ Model trained and saved in models/sign_lstm.h5")
