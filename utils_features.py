import time
import csv
import os
import winsound   # Windows only

# ==========================
# ALERT SOUND
# ==========================
def play_alert():
    frequency = 2500  # Hz
    duration = 500    # ms
    winsound.Beep(frequency, duration)


# ==========================
# FPS CALCULATION
# ==========================
prev_time = 0

def calculate_fps():
    global prev_time
    current_time = time.time()
    fps = 1 / (current_time - prev_time) if prev_time != 0 else 0
    prev_time = current_time
    return int(fps)


# ==========================
# LOGGING SYSTEM
# ==========================
log_file = "detection_log.csv"

def initialize_log():
    if not os.path.exists(log_file):
        with open(log_file, mode='w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(["Time", "Name", "Emotion", "Status"])


def log_event(name, emotion, status):
    current_time = time.strftime("%Y-%m-%d %H:%M:%S")

    with open(log_file, mode='a', newline='') as file:
        writer = csv.writer(file)
        writer.writerow([current_time, name, emotion, status])