from ultralytics import YOLO
import yaml

# Load config
with open("configs/train_config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

def main():
    # Load model
    model = YOLO(cfg["model"])

    # Train
    model.train(
        data=cfg["data"],
        imgsz=cfg["imgsz"],
        epochs=cfg["epochs"],
        batch=cfg["batch"],
        lr0=cfg["lr0"],
        workers=cfg["workers"],
        device=cfg["device"],
        project=cfg["project"],
        name=cfg["name"]
    )

if __name__ == "__main__":
    main()