"""
YOLOv8 Real-Time Object Detection for Self-Driving Car Applications
Author: Your Name
"""

import cv2
from ultralytics import YOLO
import time

# Load YOLOv8 model (nano version - fastest)
print("Loading YOLOv8 model...")
model = YOLO('yolov8n.pt')  # You can also use 'yolov8s.pt' for better accuracy
print("✅ Model loaded successfully!")

# COCO class names that are relevant for self-driving cars
RELEVANT_CLASSES = {
    0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 5: 'bus',
    7: 'truck', 9: 'traffic light', 11: 'stop sign', 12: 'parking meter'
}

# Open webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Could not open webcam")
    exit()

print("🎥 Webcam opened - Press 'q' to quit")
print(f"🔍 Detecting: {', '.join(RELEVANT_CLASSES.values())}")

# FPS calculation
prev_frame_time = 0
new_frame_time = 0

while True:
    # Read frame
    ret, frame = cap.read()
    if not ret:
        break
    
    # Calculate FPS
    new_frame_time = time.time()
    fps = 1 / (new_frame_time - prev_frame_time) if prev_frame_time != 0 else 0
    prev_frame_time = new_frame_time
    
    # Run YOLO detection
    results = model(frame, stream=True)
    
    # Process results
    for r in results:
        boxes = r.boxes
        for box in boxes:
            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # Get confidence and class
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            
            # Only show detections above 50% confidence
            if conf > 0.5:
                # Get class name
                class_name = model.names[cls]
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Create label
                label = f'{class_name}: {conf:.2f}'
                
                # Draw label background
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                cv2.rectangle(frame, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
                
                # Draw label text
                cv2.putText(frame, label, (x1, y1 - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
    
    # Display FPS
    cv2.putText(frame, f'FPS: {fps:.1f}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    # Show frame
    cv2.imshow('YOLOv8 Object Detection for Self-Driving Cars', frame)
    
    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Cleanup
cap.release()
cv2.destroyAllWindows()
print("✅ Detection stopped")