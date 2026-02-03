import tensorflow as tf

OLD_MODEL = "../models/sign_lstm.h5"
NEW_MODEL = "../models/sign_lstm_keras3"

print("Loading old model...")
model = tf.keras.models.load_model(OLD_MODEL)

print("Saving in new format...")
model.save(NEW_MODEL)  # SavedModel format

print("✅ Conversion complete")
