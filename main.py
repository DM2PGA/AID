import cv2
from ultralytics import YOLO
import pyttsx3
import time
import serial
import threading

# ---------------- SERIAL ----------------
ser = serial.Serial("COM6", 115200)

# ---------------- MODEL ----------------
model = YOLO("yolov8n.pt")

# ---------------- VOICE ----------------
engine = pyttsx3.init('sapi5')
engine.setProperty('volume', 1.0)
engine.setProperty('rate', 160)

def speak_async(text):
    thread = threading.Thread(target=lambda: speak(text))
    thread.daemon = True
    thread.start()

def speak(text):
    engine.say(text)
    engine.runAndWait()

# ---------------- CAMERA ----------------
cap = cv2.VideoCapture(0)

last_speak_time = 0
speak_delay = 0.8
last_message = ""

# 🔥 Track previous distance
prev_distance = None

print("System Started...")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.25)

    frame_width = frame.shape[1]

    closest_distance = 1.0
    closest_name = None
    closest_box = None

    # ---------------- DETECTION ----------------
    for r in results:
        for box in r.boxes:

            x1, y1, x2, y2 = box.xyxy[0]
            width = x2 - x1

            cls_id = int(box.cls[0])
            name = model.names[cls_id]
            conf = float(box.conf[0])

            # Draw box
            label = f"{name} {conf:.2f}"
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
            cv2.putText(frame, label, (int(x1), int(y1)-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

            # Distance estimation
            if width > 200:
                distance = 0.20
            elif width > 100:
                distance = 0.40
            else:
                distance = 1.0

            # Closest object
            if distance < closest_distance:
                closest_distance = distance
                closest_name = name
                closest_box = (x1, x2)

    # ---------------- GUIDANCE ----------------
    if closest_box is not None:

        x1, x2 = closest_box
        obj_center = (x1 + x2) / 2

        # Direction
        if obj_center < frame_width / 3:
            direction = "left"
        elif obj_center > 2 * frame_width / 3:
            direction = "right"
        else:
            direction = "front"

        # Distance in cm
        distance_cm = int(closest_distance * 100)

        # 🔥 Movement detection
        movement = ""
        if prev_distance is not None:
            if closest_distance < prev_distance - 0.05:
                movement = "approaching"
            elif closest_distance > prev_distance + 0.05:
                movement = "moving away"

        # Save current distance
        prev_distance = closest_distance

        # Action
        if closest_distance < 0.2:
            action = "stop"
        elif closest_distance < 0.4:
            action = "careful"
        else:
            action = ""

        # 🔥 FINAL MESSAGE
        if movement == "approaching":
            message = f"{closest_name} approaching from {direction}, {distance_cm} cm"
        elif action:
            message = f"{closest_name} {direction}, {distance_cm} cm, {action}"
        else:
            message = f"{closest_name} {direction}, {distance_cm} cm"

        # ---------------- DISPLAY ----------------
        cv2.putText(frame, message, (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        # ---------------- SPEAK ----------------
        current_time = time.time()

        if (message != last_message) or (current_time - last_speak_time > speak_delay):

            print("GUIDE:", message)

            speak_async(message)

            # Send to K210
            msg = f"{closest_name},{closest_distance}\n"
            ser.write(msg.encode())

            last_speak_time = current_time
            last_message = message

    cv2.imshow("Smart Vision System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
ser.close()