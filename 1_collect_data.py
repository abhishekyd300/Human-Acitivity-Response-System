import cv2
import mediapipe as mp
import pandas as pd
import numpy as np
import os

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Setup output file
CSV_FILE = 'dataset.csv'

# Define columns: class name, and x,y,z,v for 33 landmarks
num_coords = 33
landmarks_cols = []
for val in range(1, num_coords + 1):
    landmarks_cols += [f'x{val}', f'y{val}', f'z{val}', f'v{val}']
columns = ['class'] + landmarks_cols

# Create CSV with headers if it doesn't exist
if not os.path.exists(CSV_FILE):
    df = pd.DataFrame(columns=columns)
    df.to_csv(CSV_FILE, index=False)

cap = cv2.VideoCapture(0)

print("Starting video stream. Instructions:")
print("Press '1' to capture a STANDING pose.")
print("Press '2' to capture a SITTING pose.")
print("Press '3' to capture a SLEEPING/LAYING DOWN pose.")
print("Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
        
    # Recolor image to RGB for MediaPipe
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image.flags.writeable = False
    
    # Process
    results = pose.process(image)
    
    # Recolor back to BGR for OpenCV rendering
    image.flags.writeable = True
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    
    # Draw landmarks
    if results.pose_landmarks:
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
        
    cv2.putText(image, "Press: 1=Standing, 2=Sitting, 3=Sleeping, q=Quit", 
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
        
    cv2.imshow('Data Collection', image)
    
    key = cv2.waitKey(10) & 0xFF
    
    class_name = None
    if key == ord('1'):
        class_name = "Standing"
    elif key == ord('2'):
        class_name = "Sitting"
    elif key == ord('3'):
        class_name = "Sleeping"
    elif key == ord('q'):
        break
        
    # If a valid key was pressed and we have landmarks, save them
    if class_name and results.pose_landmarks:
        # Extract pose landmarks
        landmarks = results.pose_landmarks.landmark
        
        # Flatten the coordinates into a single list
        row = list(np.array([[landmark.x, landmark.y, landmark.z, landmark.visibility] for landmark in landmarks]).flatten())
        
        # Prepend the class name
        row.insert(0, class_name)
        
        # Append to CSV
        with open(CSV_FILE, mode='a') as f:
            f.write(','.join([str(x) for x in row]) + '\n')
            
        print(f"Captured {class_name} pose!")
        
cap.release()
cv2.destroyAllWindows()
