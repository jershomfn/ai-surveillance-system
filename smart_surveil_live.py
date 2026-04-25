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
DISTANCE_THRESHOLD = 180

PANIC_THRESHOLD = 3.0
ALARM_COOLDOWN = 8
FIRE_FRAME_THRESHOLD = 4

ACCIDENT_SPIKE_THRESHOLD = 0.85
DECELERATION_RATIO = 0.6
ACCIDENT_DISPLAY_DURATION = 8
# ==========================================

last_alarm_time = 0
prev_gray = None
fire_counter = 0

accident_state = False
accident_time = 0
motion_history = []

# ================= INPUT =================
print("1 - Live Webcam")
print("2 - Video File")
choice = input("Enter choice: ")

if choice == "1":
    cap = cv2.VideoCapture(0)
    delay = 1
else:
    video_path = input("Enter video file name: ")
    cap = cv2.VideoCapture(video_path)
    delay = 1

# ================= LOAD YOLO =================
device = "cuda" if torch.cuda.is_available() else "cpu"
model = YOLO("yolov8s.pt")
model.to(device)
print("Running on:", device)

# ================= ALARM =================
def trigger_alarm():
    global last_alarm_time
    current_time = time.time()
    if current_time - last_alarm_time > ALARM_COOLDOWN:
        winsound.PlaySound("alarm.wav",
                           winsound.SND_FILENAME | winsound.SND_ASYNC)
        last_alarm_time = current_time

# ================= FIRE =================
def detect_fire(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_fire = np.array([0,120,200])
    upper_fire = np.array([35,255,255])

    mask = cv2.inRange(hsv, lower_fire, upper_fire)
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours,_ = cv2.findContours(mask,
                                  cv2.RETR_EXTERNAL,
                                  cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 1500:
            return True
    return False

# ================= MAIN LOOP =================
while True:
    start_time = time.time()
    current_time = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame,(FRAME_WIDTH,FRAME_HEIGHT))
    display_frame = frame.copy()

    # ============ YOLO VEHICLE DETECTION ============
    results = model(frame, device=device, verbose=False)
    detections = results[0].boxes

    vehicles = []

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

    # ============ OPTICAL FLOW ============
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

    # Store motion history
    motion_history.append(motion_value)
    if len(motion_history) > 6:
        motion_history.pop(0)

    # ============ ADVANCED ACCIDENT LOGIC ============
    accident_detected = False

    if len(motion_history) >= 3:

        prev_motion = motion_history[-3]
        spike_motion = motion_history[-2]
        current_motion = motion_history[-1]

        # Condition 1: Sudden spike
        spike_condition = spike_motion > ACCIDENT_SPIKE_THRESHOLD

        # Condition 2: Deceleration after spike
        drop_condition = current_motion < spike_motion * DECELERATION_RATIO

        # Condition 3: Vehicles close (interaction)
        interaction_condition = False
        if len(vehicles) >= 2:
            centers = [((v[0]+v[2])//2, (v[1]+v[3])//2) for v in vehicles]
            for i in range(len(centers)):
                for j in range(i+1,len(centers)):
                    dx = centers[i][0] - centers[j][0]
                    dy = centers[i][1] - centers[j][1]
                    distance = math.sqrt(dx*dx + dy*dy)
                    if distance < DISTANCE_THRESHOLD:
                        interaction_condition = True

        if spike_condition and drop_condition and interaction_condition:
            accident_detected = True

    # Event latching
    if accident_detected:
        accident_state = True
        accident_time = current_time
        trigger_alarm()

    if accident_state:
        cv2.putText(display_frame,"ACCIDENT DETECTED",
                    (20,40),cv2.FONT_HERSHEY_SIMPLEX,
                    1,(0,0,255),3)

        if current_time - accident_time > ACCIDENT_DISPLAY_DURATION:
            accident_state = False

    # ============ FIRE ============
    fire_flag = detect_fire(frame)
    if fire_flag:
        fire_counter += 1
    else:
        fire_counter = 0

    if fire_counter >= FIRE_FRAME_THRESHOLD:
        cv2.putText(display_frame,"FIRE DETECTED",
                    (20,80),cv2.FONT_HERSHEY_SIMPLEX,
                    1,(0,165,255),3)
        trigger_alarm()

    # ============ PANIC ============
    if motion_value > PANIC_THRESHOLD:
        cv2.putText(display_frame,"CROWD PANIC",
                    (20,120),cv2.FONT_HERSHEY_SIMPLEX,
                    1,(255,0,0),3)

    # ============ FPS ============
    fps = 1/(time.time()-start_time)
    cv2.putText(display_frame,f"FPS: {int(fps)}",
                (20,160),cv2.FONT_HERSHEY_SIMPLEX,
                1,(0,255,255),2)

    cv2.imshow("SmartSurveil-Net",display_frame)

    if cv2.waitKey(delay)&0xFF==ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
