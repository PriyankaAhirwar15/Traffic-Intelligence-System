import cv2
import os
from ultralytics import YOLO

# 1. Load the AI model
model = YOLO('yolov8n.pt')

# 2. Check if the video file actually exists where we think it is
video_path = "data/traffic_video.mp4"

if not os.path.exists(video_path):
    print(f"❌ ERROR: I cannot find the file at {video_path}")
    print("Please make sure your video is inside the 'data' folder and named exactly 'traffic_video.mp4'")
else:
    print("✅ Video file found! Attempting to open window...")

cap = cv2.VideoCapture(video_path)

# 3. Process the video
while cap.isOpened():
    success, frame = cap.read()
    
    if success:
        # Run AI detection
        results = model(frame, conf=0.4, verbose=False) # verbose=False keeps terminal clean

        # Draw boxes
        annotated_frame = results[0].plot()

        # Show the window
        cv2.imshow("AI Traffic Detection", annotated_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        print("End of video or cannot read the frame.")
        break

cap.release()
cv2.destroyAllWindows()
print("Window closed.")