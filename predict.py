from ultralytics import YOLO

# Load your trained model
model = YOLO(r"train\weights\best.pt")

# Run prediction on one image
results = model.predict(
    source=r"test/images",
    conf=0.15,
    save=True,
    project=r"test\results",
    name="batch1"
)
