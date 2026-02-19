import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf

from keras.models import load_model
model = load_model("emotion_model.h5", compile=False)


emotion_labels = ['Angry','Disgust','Fear','Happy','Neutral','Sad','Surprise']

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

face_detection = mp_face_detection.FaceDetection(
    model_selection=1,
    min_detection_confidence=0.5
)

# Start webcam
cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = face_detection.process(rgb_frame)

    if results.detections:

        for detection in results.detections:

            bbox = detection.location_data.relative_bounding_box

            h, w, c = frame.shape

            x = int(bbox.xmin * w)
            y = int(bbox.ymin * h)
            width = int(bbox.width * w)
            height = int(bbox.height * h)

            x = max(0, x)
            y = max(0, y)

            roi_gray = cv2.cvtColor(frame[y:y+height, x:x+width], cv2.COLOR_BGR2GRAY)

            if roi_gray.size == 0:
                continue

            roi_gray = cv2.resize(roi_gray, (48,48))
            roi_gray = roi_gray / 255.0
            roi_gray = roi_gray.reshape(1,48,48,1)

            prediction = model.predict(roi_gray, verbose=0)

            emotion = emotion_labels[np.argmax(prediction)]

            cv2.rectangle(frame, (x,y), (x+width,y+height), (0,255,0), 2)

            cv2.putText(frame, emotion, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

    cv2.imshow("Multimodal Emotion Detection (MediaPipe)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
