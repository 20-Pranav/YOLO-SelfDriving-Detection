import cv2
from ultralytics import YOLO
import time

# Load model
model = YOLO('yolov8n.pt')
print("✅ YOLO loaded!")
print(f"📋 Can detect {len(model.names)} classes")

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
    
    # Detect with lower threshold
    results = model(frame, conf=0.25)
    
    # Use YOLO's built-in plotting (guaranteed to work)
    annotated_frame = results[0].plot()
    
    # Add FPS
    cv2.putText(annotated_frame, f'FPS: {fps:.1f}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    cv2.imshow('YOLO Detection', annotated_frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
