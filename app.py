import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Fashion Item Classifier", page_icon="👕")

CLASS_NAMES = ["T-shirt/top","Trouser","Pullover","Dress","Coat",
               "Sandal","Shirt","Sneaker","Bag","Ankle boot"]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("fashion_model.keras")

model = load_model()

st.title("👕 Fashion Item Classifier")
st.write(
    "Upload a photo of a clothing item (T-shirt, trouser, dress, shoe, bag, etc.) "
    "and the CNN will predict which of 10 categories it belongs to. "
    "Works best with a single item on a plain background, similar to Fashion-MNIST images."
)

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    image = Image.open(uploaded).convert("L")
    image = ImageOps.invert(image) if np.array(image).mean() > 127 else image
    image_resized = image.resize((28, 28))
    st.image(image, caption="Uploaded image", width=200)

    arr = np.array(image_resized).astype("float32").reshape(1, 28, 28, 1)
    probs = model.predict(arr, verbose=0)[0]
    pred_idx = int(np.argmax(probs))

    st.subheader(f"Prediction: **{CLASS_NAMES[pred_idx]}**")
    for name, p in sorted(zip(CLASS_NAMES, probs), key=lambda x: -x[1])[:5]:
        st.progress(float(p), text=f"{name}: {p*100:.1f}%")

st.caption("Model: 2x Conv2D + MaxPooling CNN trained on Fashion-MNIST (60,000 images, 10 classes). Train acc 91.5%, val acc 90.9%.")
