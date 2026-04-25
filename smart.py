import cv2
import numpy as np
import torch
from ultralytics import YOLO
import time
import winsound
import math

# ================= CONFIG =================
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CONF_THRESHOLD = 0.45

# Tuned based on actual video analysis
DISTANCE_THRESHOLD = 200
MOTION_THRESHOLD = 0.6
PANIC_THRESHOLD = 45

ALARM_COOLDOWN = 8
# ==========================================

last_alarm_time = 0
prev_gray = None

# ================= INPUT SELECTION =================
print("Select Input Source:")
print("1 - Live Webcam")
print("2 - Video File")

choice = input("Enter choice (1 or 2): ")

if choice == "1":
    cap = cv2.VideoCapture(0)
    delay = 1
elif choice == "2":
    video_path = input("Enter video file name (e.g., Car_Accident_1.mp4): ")
    cap = cv2.VideoCapture(video_path)
    delay = 25
else:
    cap = cv2.VideoCapture(0)
    delay = 1

# ================= LOAD MODEL =================
model = YOLO("yolov8s.pt")

if torch.cuda.is_available():
    model.to("cuda")
    print("Running on GPU")
else:
    print("Running on CPU")

# ================= ALARM =================
def trigger_alarm():
    global last_alarm_time
    current_time = time.time()

    if current_time - last_alarm_time > ALARM_COOLDOWN:
        print("ALARM TRIGGERED")
        winsound.PlaySound("alarm.wav",
                           winsound.SND_FILENAME | winsound.SND_ASYNC)
        last_alarm_time = current_time

# ================= FIRE DETECTION =================
def detect_fire(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    lower_fire = np.array([5,150,200])
    upper_fire = np.array([25,255,255])

    mask = cv2.inRange(hsv, lower_fire, upper_fire)

    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)

    contours,_ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)

    fire_flag = False
    boxes = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 3000:
            x,y,w,h = cv2.boundingRect(cnt)
            if w>40 and h>40:
                boxes.append((x,y,x+w,y+h))
                fire_flag = True

    return fire_flag, boxes

# ================= MAIN LOOP =================
while True:
    start_time = time.time()
    ret, frame = cap.read()

    if not ret:
        break

    frame = cv2.resize(frame,(FRAME_WIDTH,FRAME_HEIGHT))
    display_frame = frame.copy()

    # ================= YOLO DETECTION =================
    results = model(frame, verbose=False)
    detections = results[0].boxes

    vehicles = []
    persons = []

    for box in detections:
        confidence = float(box.conf[0])
        if confidence < CONF_THRESHOLD:
            continue

        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        x1,y1,x2,y2 = map(int, box.xyxy[0])

        if label in ["car","bus","truck"]:
            vehicles.append((x1,y1,x2,y2))
            cv2.rectangle(display_frame,(x1,y1),(x2,y2),(0,0,255),2)

        if label == "person":
            persons.append((x1,y1,x2,y2))
            cv2.rectangle(display_frame,(x1,y1),(x2,y2),(0,255,0),2)

    # ================= OPTICAL FLOW =================
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    motion_value = 0

    if prev_gray is not None:
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, gray, None,
            0.5,3,15,3,5,1.2,0
        )
        magnitude,_ = cv2.cartToPolar(flow[...,0],flow[...,1])
        motion_value = np.mean(magnitude)

    prev_gray = gray

    # ================= ACCIDENT DETECTION =================
    accident_detected = False

    if len(vehicles) >= 2:
        centers = []

        for v in vehicles:
            cx = (v[0] + v[2]) // 2
            cy = (v[1] + v[3]) // 2
            centers.append((cx, cy))

        for i in range(len(centers)):
            for j in range(i+1, len(centers)):
                dx = centers[i][0] - centers[j][0]
                dy = centers[i][1] - centers[j][1]
                distance = math.sqrt(dx*dx + dy*dy)

                if distance < DISTANCE_THRESHOLD and motion_value > MOTION_THRESHOLD:
                    accident_detected = True

    if accident_detected:
        cv2.putText(display_frame,"ACCIDENT DETECTED",
                    (20,40),cv2.FONT_HERSHEY_SIMPLEX,
                    1,(0,0,255),3)
        trigger_alarm()

    # ================= FIRE =================
    fire_flag, fire_boxes = detect_fire(frame)

    if fire_flag:
        for box in fire_boxes:
            cv2.rectangle(display_frame,
                          (box[0],box[1]),
                          (box[2],box[3]),
                          (0,165,255),2)

        cv2.putText(display_frame,"FIRE DETECTED",
                    (20,80),cv2.FONT_HERSHEY_SIMPLEX,
                    1,(0,165,255),3)
        trigger_alarm()

    # ================= PANIC =================
    if motion_value > PANIC_THRESHOLD:
        cv2.putText(display_frame,"CROWD PANIC",
                    (20,120),cv2.FONT_HERSHEY_SIMPLEX,
                    1,(255,0,0),3)
        trigger_alarm()

    # ================= FPS =================
    fps = 1/(time.time()-start_time)
    cv2.putText(display_frame,f"FPS: {int(fps)}",
                (20,160),cv2.FONT_HERSHEY_SIMPLEX,
                1,(0,255,255),2)

    cv2.imshow("SmartSurveil-Net",display_frame)

    if cv2.waitKey(delay)&0xFF==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
