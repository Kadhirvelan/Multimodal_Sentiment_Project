import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from deepface import DeepFace
import os
import time

from yolo_detector import detect_faces_yolo
from utils_features import play_alert, calculate_fps, log_event, initialize_log

# ==========================
# LOAD EMOTION MODEL
# ==========================

emotion_model = load_model("emotion_model_optimized.h5", compile=False)

emotion_labels = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']

# ==========================
# CRIMINAL DATABASE PATH
# ==========================

criminal_db_path = "criminal_database"

# ==========================
# MEDIAPIPE FACE DETECTION
# ==========================

mp_face_detection = mp.solutions.face_detection

face_detection = mp_face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.5
)

# ==========================
# INITIALIZE LOG FILE
# ==========================

initialize_log()

# ==========================
# START WEBCAM
# ==========================

cap = cv2.VideoCapture(0)

print("Criminal Emotion Detection System Started")

last_name = "Unknown"
last_alert_time = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_detection.process(rgb_frame)

    faces = []
    used_yolo = False

    # ==========================
    # 1. MEDIAPIPE (PRIMARY)
    # ==========================
    if results.detections:
        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            h, w, _ = frame.shape

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            x = max(0, x)
            y = max(0, y)

            faces.append((x, y, width, height))

    # ==========================
    # 2. YOLO (FALLBACK)
    # ==========================
    if len(faces) == 0:
        faces = detect_faces_yolo(frame)
        used_yolo = True

    # Reduce flicker → only first face
    faces = faces[:1]

    # ==========================
    # PROCESS EACH FACE
    # ==========================
    for (x, y, width, height) in faces:

        face = frame[y:y+height, x:x+width]

        if face.size == 0:
            continue

        # ==========================
        # EMOTION DETECTION
        # ==========================
        try:
            gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (48,48))
            gray = gray / 255.0
            gray = gray.reshape(1,48,48,1)

            prediction = emotion_model.predict(gray, verbose=0)
            emotion = emotion_labels[np.argmax(prediction)]

        except:
            emotion = "N/A"

        # Skip emotion for side/small faces
        if width < 80:
            emotion = "N/A"

        # ==========================
        # CRIMINAL DETECTION
        # ==========================
        try:
            result = DeepFace.find(
                img_path=face,
                db_path=criminal_db_path,
                enforce_detection=False,
                silent=True
            )

            if len(result) > 0 and len(result[0]) > 0:
                identity_path = result[0]['identity'][0]
                name = os.path.basename(identity_path)
                criminal_detected = True
                last_name = name
            else:
                name = "Unknown"
                criminal_detected = False

        except:
            name = last_name
            criminal_detected = False

        # ==========================
        # RISK LEVEL LOGIC
        # ==========================
        if criminal_detected:

            if emotion in ["Angry", "Fear", "Disgust"]:
                status = "HIGH RISK"
                color = (0,0,255)
            else:
                status = "CRIMINAL DETECTED"
                color = (0,165,255)

        else:
            status = "SAFE"
            color = (0,255,0)

        # ==========================
        # ALERT + LOGGING
        # ==========================
        current_time = time.time()

        if status == "HIGH RISK":
            # Prevent continuous alert spam (every 3 seconds)
            if current_time - last_alert_time > 3:
                play_alert()
                last_alert_time = current_time

            log_event(name, emotion, status)

        # ==========================
        # DISPLAY RESULTS
        # ==========================
        cv2.rectangle(frame, (x,y), (x+width,y+height), color, 2)

        cv2.putText(frame, f"Name: {name}", (x, y-60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.putText(frame, f"Emotion: {emotion}", (x, y-30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        cv2.putText(frame, f"Status: {status}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # ==========================
    # FPS DISPLAY
    # ==========================
    fps = calculate_fps()

    cv2.putText(frame, f"FPS: {fps}", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

    # ==========================
    # YOLO MODE INDICATOR
    # ==========================
    if used_yolo:
        cv2.putText(frame, "YOLO MODE", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imshow("Criminal Emotion Detection System", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()