import yaml
from ultralytics import YOLO
import os

def load_config(config_path="configs/predict_config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def run_inference(cfg):
    model = YOLO(cfg["weights"])

    results = model.predict(
        source=cfg["source"],
        conf=cfg.get("conf", 0.25),
        save=cfg.get("save", True),
        save_txt=cfg.get("save_txt", True),
        show=cfg.get("show", False),
        project=cfg.get("project", "runs/predict"),
        name=cfg.get("name", "hand_sign_eval"),
        device=cfg.get("device", "cuda"),
    )

    output_path = os.path.join(cfg["project"], cfg["name"])
    print(f"[✔] Prediction done. Results saved at: {output_path}")
    return results

if __name__ == "__main__":
    config = load_config()
    run_inference(config)
