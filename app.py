from flask import Flask, render_template, request, redirect, send_from_directory, url_for
import numpy as np
import json
import uuid
import keras
import os

# ==============================================================================
# 1. COMPATIBILITY PATCH
# Prevents "Unrecognized keyword: quantization_config" in Keras 2.15
# ==============================================================================
from keras.layers import Dense, Layer, InputLayer

def patch_layer(cls):
    original_init = cls.__init__
    def patched_init(self, *args, **kwargs):
        kwargs.pop('quantization_config', None)
        # Remove other deprecated kwargs for compatibility
        for key in ['batch_shape', 'sparse', 'ragged', 'optional']:
            kwargs.pop(key, None)
        return original_init(self, *args, **kwargs)
    cls.__init__ = patched_init

def patch_from_config(cls):
    if hasattr(cls, 'from_config'):
        original_from_config = cls.from_config
        @classmethod
        def patched_from_config(cls, config):
            if isinstance(config, dict):
                config.pop('quantization_config', None)
                for key in ['batch_shape', 'sparse', 'ragged', 'optional']:
                    config.pop(key, None)
            return original_from_config(config)
        cls.from_config = patched_from_config

patch_layer(Dense)
patch_layer(Layer)
patch_layer(InputLayer)
patch_from_config(Dense)
patch_from_config(Layer)
patch_from_config(InputLayer)
# ==============================================================================

app = Flask(__name__)

# Ensure the upload directory exists
UPLOAD_FOLDER = 'uploadimages'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ==============================================================================
# 2. MODEL LOADING (Absolute Path Fix)
# ==============================================================================
print("--- Initializing Plant Disease System ---")

# Dynamically find the path based on your folder structure in image_3ca357.png
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "plant_disease_recog_model_pwp.keras")

print(f"Looking for model at: {MODEL_PATH}")

try:
    # compile=False avoids optimizer mismatch errors
    model = keras.models.load_model(MODEL_PATH, compile=False)
    print("SUCCESS: Model loaded successfully!")
except Exception as e:
    print(f"FATAL ERROR: Could not load model. Reason: {e}")
    model = None

# ==============================================================================
# 3. DATA & LABELS
# ==============================================================================
with open("plant_disease.json", 'r') as file:
    plant_disease_data = json.load(file)

# ==============================================================================
# 4. ROUTES & LOGIC
# ==============================================================================

@app.route('/uploadimages/<path:filename>')
def uploaded_images(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route('/', methods=['GET'])
def home():
    return render_template('home.html')

def extract_features(image_path):
    # Match the EfficientNetB4 160x160 input size
    img = keras.utils.load_img(image_path, target_size=(160, 160))
    img_array = keras.utils.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

def model_predict(image_path):
    if model is None:
        return {"name": "System Error", "cause": "Model not loaded", "cure": "Check Terminal"}
    
    img = extract_features(image_path)
    prediction = model.predict(img)
    result_index = np.argmax(prediction)
    
    # Return the dictionary (name, cause, cure) for the predicted index
    return plant_disease_data[result_index]

@app.route('/upload/', methods=['POST', 'GET'])
def uploadimage():
    if request.method == "POST":
        if 'img' not in request.files:
            return redirect(url_for('home'))
        
        user_file = request.files['img']
        if user_file.filename == '':
            return redirect(url_for('home'))

        # Save with unique name to prevent caching issues
        unique_filename = f"temp_{uuid.uuid4().hex}_{user_file.filename}"
        save_path = os.path.join(UPLOAD_FOLDER, unique_filename)
        user_file.save(save_path)
        
        print(f"Analyzing: {unique_filename}")
        prediction_dict = model_predict(save_path)
        
        return render_template('home.html', 
                               result=True, 
                               imagepath=f'/uploadimages/{unique_filename}', 
                               prediction=prediction_dict)
    
    return redirect(url_for('home'))

if __name__ == "__main__":
    app.run(debug=False, port=5000)