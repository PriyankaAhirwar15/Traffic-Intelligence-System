import streamlit as st
import cv2
from ultralytics import YOLO
import numpy as np
from PIL import Image

st.title("🚦 AI Traffic Intelligence System")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

model = YOLO('yolov8n.pt')

if uploaded_file is not None:
    # Open the image
    image = Image.open(uploaded_file)
    
    # --- THIS IS THE FIX ---
    image = image.convert("RGB") 
    # -----------------------

    img_array = np.array(image)
    results = model(img_array)
    annotated_img = results[0].plot()
    st.image(annotated_img, caption="AI Detection Result")