import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import cv2
import time
import numpy as np
import os

model_path = "../models/face_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
FaceLandmarkerResult = mp.tasks.vision.FaceLandmarkerResult
VisionRunningMode = mp.tasks.vision.RunningMode

# Mouth landmark indices for MediaPipe Face Mesh
MOUTH_INDICES = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 
    14, 87, 178, 88, 95, 185, 40, 39, 37, 0, 267, 269, 270, 409, 415, 310, 
    311, 312, 13, 82, 81, 80, 191, 78, 62, 76
]

latest_landmarks = None

def print_result(result: FaceLandmarkerResult, output_image: mp.Image, timestamp_ms: int):
    global latest_landmarks
    if result.face_landmarks:
        latest_landmarks = result.face_landmarks[0]

options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.LIVE_STREAM,
    result_callback=print_result)

def main():
    global latest_landmarks
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return

    with FaceLandmarker.create_from_options(options) as landmarker:
        # Camera 2 works for me, but default should be 0.
        cap = cv2.VideoCapture(2)
        
        if not cap.isOpened():
            print("Error: Could not open camera.")
            return
        
        print("q or ESC key to exit.")

        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                continue

            # Convert to RGB as MediaPipe expects it
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
            
            # timestamp
            timestamp_ms = int(time.time() * 1000)
            landmarker.detect_async(mp_image, timestamp_ms)

            # Draw mouth landmarks
            if latest_landmarks:
                ih, iw, _ = image.shape
                for idx in MOUTH_INDICES:
                    lm = latest_landmarks[idx]
                    x, y = int(lm.x * iw), int(lm.y * ih)
                    cv2.circle(image, (x, y), 2, (255, 0, 255), -1)

            cv2.imshow('MediaPipe Mouth Landmarks Verification', image)
            
            if cv2.waitKey(1) & 0xFF == 27 or cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
