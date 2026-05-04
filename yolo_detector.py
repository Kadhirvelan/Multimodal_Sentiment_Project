from ultralytics import YOLO

# Load YOLO model (auto-download)
yolo_model = YOLO("yolov8n.pt")

def detect_faces_yolo(frame):
    faces = []

    results = yolo_model(frame)

    for result in results:
        for box in result.boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            width = x2 - x1
            height = y2 - y1

            # Crop upper body (approx face region)
            y2 = y1 + int(height * 0.5)

            faces.append((x1, y1, width, y2 - y1))

    return faces