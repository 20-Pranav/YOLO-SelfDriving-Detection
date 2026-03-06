"""
YOLOv8 for Self-Driving Car Applications
Detects vehicles, pedestrians, traffic signs, and traffic lights
"""

import cv2
from ultralytics import YOLO
import time

# Load model
model = YOLO('yolov8s.pt')  # Using small model for balance of speed/accuracy

# Self-driving car relevant classes (COCO dataset indices)
SDC_CLASSES = {
    0: 'person',        # Pedestrian
    1: 'bicycle',       # Cyclist
    2: 'car',           # Vehicle
    3: 'motorcycle',    # Motorcycle
    5: 'bus',           # Bus
    7: 'truck',         # Truck
    9: 'traffic light', # Traffic signal
    11: 'stop sign',    # Stop sign
    12: 'parking meter' # Parking meter
}

print("🚗 Self-Driving Car Object Detection System")
print(f"Detecting: {', '.join(SDC_CLASSES.values())}")

cap = cv2.VideoCapture(0)
prev_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Calculate FPS
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time
    
    # Detect
    results = model(frame, classes=list(SDC_CLASSES.keys()))
    
    # Process results
    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            if conf > 0.6:  # Higher threshold for safety
                class_name = SDC_CLASSES[cls]
                
                # Color coding for different object types
                if cls == 0: color = (255, 0, 0)      # Person - Blue
                elif cls in [2, 5, 7]: color = (0, 255, 0)  # Vehicles - Green
                elif cls in [9, 11]: color = (0, 0, 255)     # Traffic signs - Red
                else: color = (255, 255, 0)                   # Others - Cyan
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f'{class_name}: {conf:.2f}'
                cv2.putText(frame, label, (x1, y1-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    # Display info
    cv2.putText(frame, f'FPS: {fps:.1f}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.putText(frame, 'Self-Driving Car Detection System', (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow('Self-Driving Car Object Detection', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()