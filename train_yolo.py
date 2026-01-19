from ultralytics import YOLO

# Load YOLO model (small & fast)
model = YOLO("yolov8n.pt")

# Train the model
model.train(
    data=r"train\data.yaml",
    epochs=5,
    imgsz=640
)
