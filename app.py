import streamlit as st
from ultralytics import YOLO
import cv2
from PIL import Image
import numpy as np
import tempfile
import time

# Load model
model = YOLO('model.pt')  # Replace with your actual .pt file

st.set_page_config(page_title="Drone Detector", layout="wide")

# Title & layout
st.title("🛸 Drone Detection App")
st.markdown("Upload an **image**, **video**, or use your **webcam** to detect drones using a YOLO model.")

option = st.sidebar.selectbox("Choose Input Type", ["Image", "Video", "Webcam"])
confidence_threshold = st.sidebar.slider("Confidence Threshold", 0.25, 1.0, 0.5, 0.05)

def draw_boxes(results, frame):
    for result in results:
        for box in result.boxes:
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            if conf >= confidence_threshold:
                label = model.names[cls]
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                text = f"{label}: {conf:.2f}"
                cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return frame

# --- IMAGE ---
if option == "Image":
    uploaded_file = st.file_uploader("Upload Image", type=['jpg', 'jpeg', 'png'])
    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")
        img_np = np.array(image)
        results = model(img_np)
        annotated = draw_boxes(results, img_np.copy())
        st.image(annotated, caption="Detected Image", use_column_width=True)

# --- VIDEO ---
elif option == "Video":
    uploaded_video = st.file_uploader("Upload Video", type=["mp4", "mov", "avi"])
    if uploaded_video:
        tfile = tempfile.NamedTemporaryFile(delete=False)
        tfile.write(uploaded_video.read())
        cap = cv2.VideoCapture(tfile.name)

        stframe = st.empty()
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame)
            annotated_frame = draw_boxes(results, frame)
            stframe.image(annotated_frame, channels="BGR", use_column_width=True)
        cap.release()

# --- WEBCAM ---
elif option == "Webcam":
    run = st.checkbox('Start Webcam')
    st.warning("For webcam access, run via `streamlit run drone_app.py`")

    if run:
        cap = cv2.VideoCapture(0)
        stframe = st.empty()

        while run:
            ret, frame = cap.read()
            if not ret:
                st.error("Failed to capture webcam frame.")
                break
            results = model(frame)
            annotated_frame = draw_boxes(results, frame)
            stframe.image(annotated_frame, channels="BGR", use_column_width=True)
        cap.release()
