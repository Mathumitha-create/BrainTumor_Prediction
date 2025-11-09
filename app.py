import streamlit as st
import tensorflow as tf  # type: ignore[import]
from tensorflow import keras  # type: ignore[import]
import numpy as np
from tensorflow.keras.applications.efficientnet import preprocess_input  # type: ignore[import]
from PIL import Image, ImageOps
import os

# -------------------------------
# App Title and Config
# -------------------------------
st.set_page_config(page_title="🧠 Brain Tumor Detection", layout="centered")
st.title("🧠 Brain Tumor Detection — MRI Classification")
st.write("Upload an MRI image and the model will predict: **glioma**, **meningioma**, **notumor**, or **pituitary**")

# -------------------------------
# Load Model
# -------------------------------
MODEL_PATH = "brain_tumor_multiclass_model.h5"
CLASS_LABELS = ['glioma', 'meningioma', 'notumor', 'pituitary']

@st.cache_resource
def load_model(path):
    # use the keras namespace to avoid attribute-access issues in some editors
    return keras.models.load_model(path)

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found at: {os.path.abspath(MODEL_PATH)}. Train and save the model first.")
    st.stop()

model = load_model(MODEL_PATH)

# Determine the model's expected input size from the loaded model so uploaded
# images are resized to the correct shape. Fall back to 150x150 if unavailable.
try:
    _in_shape = model.input_shape
    if _in_shape and len(_in_shape) >= 3 and _in_shape[1] and _in_shape[2]:
        TARGET_SIZE = (int(_in_shape[1]), int(_in_shape[2]))
    else:
        TARGET_SIZE = (150, 150)
except Exception:
    TARGET_SIZE = (150, 150)

# -------------------------------
# Preprocessing Function
# -------------------------------
def preprocess_image(image: Image.Image):
    image = image.convert("RGB")
    # Use TARGET_SIZE determined from the model to avoid shape mismatches.
    # Pick a resampling filter that's compatible across Pillow versions.
    # Use getattr to avoid static attribute access issues in type stubs
    if hasattr(Image, "Resampling"):
        resample_filter = getattr(Image, "Resampling").LANCZOS
    else:
        # fallback to Image.LANCZOS if present, otherwise numeric fallback
        resample_filter = getattr(Image, "LANCZOS", 3)

    image = ImageOps.fit(image, TARGET_SIZE, method=resample_filter)
    img_array = np.asarray(image).astype("float32")
    # Use the same preprocessing used during training (EfficientNet preprocess)
    img_array = preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -------------------------------
# Prediction Function
# -------------------------------
def predict(image: Image.Image):
    processed = preprocess_image(image)
    preds = model.predict(processed)
    label_index = np.argmax(preds)
    confidence = float(np.max(preds))
    label = CLASS_LABELS[label_index]
    return label, confidence, preds[0]

# -------------------------------
# Streamlit Interface
# -------------------------------
uploaded_file = st.file_uploader("📤 Upload an MRI image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="🖼️ Uploaded MRI Image", use_container_width=True)

    if st.button("🔍 Predict"):
        with st.spinner("Analyzing..."):
            label, confidence, probs = predict(image)
        st.success(f"**Prediction:** {label}  \n**Confidence:** {confidence*100:.2f}%")

        st.write("### Confidence Levels:")
        for i, cls in enumerate(CLASS_LABELS):
            st.write(f"{cls}: {probs[i]*100:.2f}%")

