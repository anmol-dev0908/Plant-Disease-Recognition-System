import os
import tensorflow as tf
import traceback

# Dynamically find the path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "plant_disease_recog_model_pwp.keras")

print(f"Looking for model at: {MODEL_PATH}")
print(f"File exists: {os.path.exists(MODEL_PATH)}")

try:
    # compile=False avoids optimizer mismatch errors
    model = tf.keras.models.load_model(MODEL_PATH, compile=False)
    print("SUCCESS: Model loaded successfully!")
    print(f"Model input shape: {model.input_shape}")
except Exception as e:
    print(f"FATAL ERROR: Could not load model. Reason: {e}")
    traceback.print_exc()