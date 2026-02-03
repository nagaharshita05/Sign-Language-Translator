# scripts/create_dataset.py

import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

DATA_PATH = "../processed_data"

actions = os.listdir(DATA_PATH)

X = []
y = []

for action in actions:
    files = os.listdir(os.path.join(DATA_PATH, action))
    for file in files:
        data = np.load(os.path.join(DATA_PATH, action, file))
        X.append(data)
        y.append(action)

X = np.array(X)
le = LabelEncoder()
y = le.fit_transform(y)
y = to_categorical(y)

np.save("../X.npy", X)
np.save("../y.npy", y)
np.save("../classes.npy", le.classes_)

print("✅ Dataset ready! X.npy, y.npy and classes.npy saved.")
