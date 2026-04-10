import cv2
import mediapipe as mp
import time
import random
import math
import numpy as np

NUM_PARTICLES = 1500
particles = []
for _ in range(NUM_PARTICLES):
    particles.append([random.randint(0, 640), random.randint(0, 480)])

model_path = 'hand_landmarker.task' 
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.VIDEO,
    num_hands=2
)

detector = HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success: break
    frame = cv2.flip(frame, 1) 
    h, w, _ = frame.shape

    timestamp = int(time.time() * 1000)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect_for_video(mp_image, timestamp)

    targets = [] 

    if result.hand_landmarks:
        for hand_landmarks in result.hand_landmarks:
            itip = hand_landmarks[8]
            ttip = hand_landmarks[4]
            
            dist = math.sqrt((itip.x - ttip.x)**2 + (itip.y - ttip.y)**2)
            is_fist = dist < 0.08 
            
            tx, ty = int(itip.x * w), int(itip.y * h)
            targets.append((tx, ty, is_fist))
            
            color = (0, 255, 0) if is_fist else (0, 0, 255)
            cv2.circle(frame, (tx, ty), 10, color, -1)

    for p in particles:
        if targets:
            closest = min(targets, key=lambda t: (t[0]-p[0])**2 + (t[1]-p[1])**2)
            tx, ty, is_fist = closest
            
            dx = tx - p[0]
            dy = ty - p[1]
            
            if is_fist:
                p[0] += dx * 0.1
                p[1] += dy * 0.1
            else:
                dist_sq = dx**2 + dy**2
                if dist_sq < 20000: 
                    p[0] -= dx * 0.05
                    p[1] -= dy * 0.05
            
            p[0] += random.uniform(-2, 2)
            p[1] += random.uniform(-2, 2)
        else:
            p[0] += random.uniform(-1, 1)
            p[1] += random.uniform(-1, 1)

        p[0] = np.clip(p[0], 0, w)
        p[1] = np.clip(p[1], 0, h)

        cv2.circle(frame, (int(p[0]), int(p[1])), 3, (255, 0, 255), -1)

    cv2.imshow('Hand Gesture Particles', frame)
    if cv2.waitKey(1) & 0xFF == 27: break

detector.close()
cap.release()
cv2.destroyAllWindows()