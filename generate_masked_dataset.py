import cv2
import os

input_path = "dataset/train"
output_path = "dataset_masked/train"

os.makedirs(output_path, exist_ok=True)

for emotion in os.listdir(input_path):

    emotion_input = os.path.join(input_path, emotion)
    emotion_output = os.path.join(output_path, emotion)

    os.makedirs(emotion_output, exist_ok=True)

    for img_name in os.listdir(emotion_input):

        img_path = os.path.join(emotion_input, img_name)

        img = cv2.imread(img_path)

        if img is None:
            continue

        h, w, _ = img.shape

        # Create mask covering lower face
        mask_start = int(h * 0.5)

        cv2.rectangle(
            img,
            (0, mask_start),
            (w, h),
            (0, 0, 0),
            -1
        )

        save_path = os.path.join(emotion_output, img_name)

        cv2.imwrite(save_path, img)

print("Masked dataset created successfully")
