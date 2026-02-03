import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, LSTM, Dense, Dropout, Flatten, TimeDistributed
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# --------------------------
# 1. Load data
# --------------------------
X = np.load(r'D:\Project\models\X.npy')
y = np.load(r'D:\Project\models\y.npy')

print("X shape:", X.shape)
print("y shape:", y.shape)
print("y sample:", y[:10])

# --------------------------
# 2. Handle labels safely
# --------------------------
if len(y.shape) == 1:  # 1D labels
    # If string labels, encode
    if y.dtype.type is np.str_ or y.dtype.type is np.object_:
        le = LabelEncoder()
        y = le.fit_transform(y)
        class_names = le.classes_
    else:
        class_names = np.unique(y)
elif len(y.shape) == 2 and y.shape[1] == 1:  # 2D column vector
    y = y.flatten()
    class_names = np.unique(y)
elif len(y.shape) == 2:  # already one-hot
    class_names = np.arange(y.shape[1])
else:
    raise ValueError("y has unsupported shape: " + str(y.shape))

num_classes = len(class_names)
print("Detected number of classes:", num_classes)

# Convert to categorical if needed
if len(y.shape) == 1:
    y_cat = to_categorical(y, num_classes=num_classes)
else:
    y_cat = y

# --------------------------
# 3. Split dataset
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42, stratify=y
)

# --------------------------
# 4. Prepare X for CNN+LSTM
# --------------------------
# Make sure X has 3 dimensions: (samples, timesteps, features)
if len(X_train.shape) == 2:
    X_train = X_train[:, :, np.newaxis]
    X_test = X_test[:, :, np.newaxis]

# Add channel dimension for TimeDistributed Conv1D: (samples, timesteps, features, 1)
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], X_train.shape[2], 1))
X_test = X_test.reshape((X_test.shape[0], X_test.shape[1], X_test.shape[2], 1))

# --------------------------
# 5. Build CNN+LSTM
# --------------------------
timesteps = X_train.shape[1]
features = X_train.shape[2]

model = Sequential()
model.add(TimeDistributed(Conv1D(64, 3, activation='relu'), input_shape=(timesteps, features, 1)))
model.add(TimeDistributed(MaxPooling1D(2)))
model.add(TimeDistributed(Flatten()))
model.add(LSTM(64))
model.add(Dropout(0.5))
model.add(Dense(num_classes, activation='softmax'))

model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])

# --------------------------
# 6. Train quickly
# --------------------------
model.fit(X_train, y_train, epochs=5, batch_size=32, validation_split=0.1)

# --------------------------
# 7. Evaluate
# --------------------------
y_pred_probs = model.predict(X_test)
y_pred = y_pred_probs.argmax(axis=1)
y_true = y_test.argmax(axis=1)

acc = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred, average='weighted')
cm = confusion_matrix(y_true, y_pred)

print("Accuracy:", acc)
print("F1 Score:", f1)
print("Confusion Matrix:\n", cm)

# --------------------------
# 8. Plot confusion matrix
# --------------------------
plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title("Confusion Matrix")
plt.show()
