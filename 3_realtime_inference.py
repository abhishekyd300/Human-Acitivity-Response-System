import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pandas as pd
import pickle
import os
import time
import warnings

# Suppress scikit-learn warnings about feature names
warnings.filterwarnings("ignore", category=UserWarning)

MODEL_FILE = 'model.pkl'

if not os.path.exists(MODEL_FILE):
    print(f"Error: {MODEL_FILE} not found. Please run 2_train_model.py to train the model first.")
    exit()

# Load the trained model
with open(MODEL_FILE, 'rb') as f:
    model = pickle.load(f)

# Task setup
model_path = 'pose_landmarker.task'
if not os.path.exists(model_path):
    print("Downloading MediaPipe model...")
    import urllib.request
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
        model_path
    )

base_options = python.BaseOptions(model_asset_path=model_path)
options = vision.PoseLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO)

landmarker = vision.PoseLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

colors = {
    'Standing': (0, 255, 0),    # Green
    'Sitting': (255, 165, 0),   # Orange
    'Sleeping': (0, 0, 255)     # Red
}

print("Starting Real-time Inference... Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    timestamp_ms = int(time.time() * 1000)
    
    results = landmarker.detect_for_video(mp_image, timestamp_ms)
    
    if results.pose_landmarks:
        landmarks = results.pose_landmarks[0]
        
        h, w, _ = frame.shape
        for lm in landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)
        
        try:
            # We must only extract x,y since the online dataset only used 66 features (x, y)
            row = []
            for lm in landmarks:
                row.extend([lm.x, lm.y])
            
            # Prediction
            X = pd.DataFrame([row])
            pose_class = model.predict(X)[0]
            pose_prob = model.predict_proba(X)[0]
            prob = max(pose_prob)
            
            # Display
            color = colors.get(pose_class, (255, 255, 255))
            cv2.rectangle(frame, (0,0), (250, 60), (245, 117, 16), -1)
            cv2.putText(frame, 'ACTIVITY', (95,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(frame, pose_class, (90,40), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)
            cv2.putText(frame, 'PROB', (15,12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(frame, f"{prob:.2f}", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)
            
        except Exception as e:
            pass
            
    cv2.imshow('HAR Real-time Prediction', frame)
    
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break
        
landmarker.close()
cap.release()
cv2.destroyAllWindows()
