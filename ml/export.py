#!/usr/bin/env python3
"""
Export YOLO model to ONNX format for inference
"""
import argparse
from ultralytics import YOLO
from pathlib import Path

def export_model(weights_path, format="onnx", device="cpu"):
    """Export YOLO model to specified format"""
    
    # Load model
    model = YOLO(weights_path)
    
    # Export model
    export_path = model.export(
        format=format,
        device=device,
        dynamic=False,
        simplify=True,
        opset=11
    )
    
    print(f"Model exported to: {export_path}")
    
    # Move to models directory
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    export_file = Path(export_path)
    target_path = models_dir / f"best.{format}"
    
    if export_file.exists():
        import shutil
        shutil.move(str(export_file), str(target_path))
        print(f"Model moved to: {target_path}")
    
    return str(target_path)

def main():
    parser = argparse.ArgumentParser(description="Export YOLO model")
    parser.add_argument("--weights", default="ml/runs/last/weights/best.pt", 
                       help="Path to weights file")
    parser.add_argument("--format", default="onnx", 
                       choices=["onnx", "torchscript", "tflite"],
                       help="Export format")
    parser.add_argument("--device", default="cpu", 
                       help="Device for export")
    
    args = parser.parse_args()
    
    if not Path(args.weights).exists():
        print(f"Weights file not found: {args.weights}")
        print("Please train a model first or provide correct weights path")
        return
    
    try:
        export_path = export_model(args.weights, args.format, args.device)
        print(f"Export completed successfully: {export_path}")
    except Exception as e:
        print(f"Export failed: {e}")

if __name__ == "__main__":
    main()