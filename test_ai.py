from ultralytics import YOLO

# Load a pre-trained AI model (the "brain")
model = YOLO('yolov8n.pt')

print("Success! The AI 'brain' is loaded and ready.")