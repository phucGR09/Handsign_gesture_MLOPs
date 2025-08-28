#!/usr/bin/env python3
"""
Register trained model to MLflow Model Registry
"""
import argparse
import mlflow
import mlflow.onnx
import onnx
from pathlib import Path
import json
import yaml
from datetime import datetime

def load_model_metrics(results_path="ml/runs/last/results.csv"):
    """Load training metrics from YOLO results"""
    import pandas as pd
    
    metrics = {}
    
    if Path(results_path).exists():
        try:
            df = pd.read_csv(results_path)
            # Get final epoch metrics
            final_row = df.iloc[-1]
            
            # Extract key YOLO metrics
            metrics.update({
                "final_epoch": int(final_row.get("epoch", 0)),
                "train_loss": float(final_row.get("train/box_loss", 0)) if "train/box_loss" in final_row else 0,
                "val_loss": float(final_row.get("val/box_loss", 0)) if "val/box_loss" in final_row else 0,
                "precision": float(final_row.get("metrics/precision(B)", 0)) if "metrics/precision(B)" in final_row else 0,
                "recall": float(final_row.get("metrics/recall(B)", 0)) if "metrics/recall(B)" in final_row else 0,
                "map50": float(final_row.get("metrics/mAP50(B)", 0)) if "metrics/mAP50(B)" in final_row else 0,
                "map50_95": float(final_row.get("metrics/mAP50-95(B)", 0)) if "metrics/mAP50-95(B)" in final_row else 0,
            })
        except Exception as e:
            print(f"Warning: Could not load training metrics: {e}")
    
    return metrics

def load_dataset_info():
    """Load dataset information"""
    dataset_info = {}
    
    # Load from data.yaml
    data_yaml_path = Path("ml/data/datasets/data.yaml")
    if data_yaml_path.exists():
        with open(data_yaml_path, "r") as f:
            data_config = yaml.safe_load(f)
            dataset_info.update({
                "num_classes": data_config.get("nc", 0),
                "class_names": data_config.get("names", []),
                "dataset_source": data_config.get("roboflow", {}).get("url", "unknown"),
            })
    
    return dataset_info

def register_model(model_path, run_name="handsign-yolo", model_name="handsign-gesture-detector"):
    """Register model to MLflow"""
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    # Set MLflow tracking URI
    mlflow.set_tracking_uri("http://localhost:5000")
    
    # Load model metadata
    metrics = load_model_metrics()
    dataset_info = load_dataset_info()
    
    # Start MLflow run
    with mlflow.start_run(run_name=f"{run_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        
        # Log parameters
        mlflow.log_param("model_type", "YOLOv9")
        mlflow.log_param("model_format", "ONNX")
        mlflow.log_param("input_size", 640)
        mlflow.log_param("num_classes", dataset_info.get("num_classes", 28))
        
        # Log dataset info
        for key, value in dataset_info.items():
            if isinstance(value, (str, int, float)):
                mlflow.log_param(f"dataset_{key}", value)
        
        # Log metrics
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(key, value)
        
        # Log model artifacts
        if Path("ml/runs/last/weights/best.pt").exists():
            mlflow.log_artifact("ml/runs/last/weights/best.pt", "pytorch_model")
        
        # Log ONNX model
        try:
            # Load ONNX model
            onnx_model = onnx.load(model_path)
            
            # Register ONNX model
            mlflow.onnx.log_model(
                onnx_model=onnx_model,
                artifact_path="model",
                registered_model_name=model_name,
                signature=None,  # Will be inferred
            )
            
            print(f"✅ Model registered successfully: {model_name}")
            
        except Exception as e:
            print(f"❌ Error registering ONNX model: {e}")
            # Fallback: just log as artifact
            mlflow.log_artifact(model_path, "onnx_model")
            print(f"✅ Model logged as artifact: {model_path}")
        
        # Log training config
        config_path = Path("ml/configs/train_config.yaml")
        if config_path.exists():
            mlflow.log_artifact(str(config_path), "config")
        
        # Log class names
        if dataset_info.get("class_names"):
            class_names_file = "class_names.json"
            with open(class_names_file, "w") as f:
                json.dump(dataset_info["class_names"], f, indent=2)
            mlflow.log_artifact(class_names_file, "metadata")
            Path(class_names_file).unlink()  # Clean up temp file
        
        # Get run info
        run_info = mlflow.active_run().info
        
        print(f"📊 MLflow Run ID: {run_info.run_id}")
        print(f"🔗 MLflow UI: http://localhost:5000/#/experiments/{run_info.experiment_id}/runs/{run_info.run_id}")
        
        # Model performance summary
        print("\n📈 Model Performance Summary:")
        print(f"   - mAP@50: {metrics.get('map50', 0):.3f}")
        print(f"   - mAP@50-95: {metrics.get('map50_95', 0):.3f}")
        print(f"   - Precision: {metrics.get('precision', 0):.3f}")
        print(f"   - Recall: {metrics.get('recall', 0):.3f}")
        print(f"   - Classes: {dataset_info.get('num_classes', 0)}")
        
        return run_info.run_id

def promote_model(model_name, run_id, stage="Staging", threshold=0.7):
    """Promote model to specific stage if performance is good"""
    
    mlflow.set_tracking_uri("http://localhost:5000")
    client = mlflow.tracking.MlflowClient()
    
    try:
        # Get latest version of registered model
        latest_versions = client.get_latest_versions(model_name, stages=["None"])
        
        if not latest_versions:
            print(f"❌ No versions found for model {model_name}")
            return False
        
        latest_version = latest_versions[0]
        
        # Get metrics from the run
        run = client.get_run(run_id)
        map50 = float(run.data.metrics.get("map50", 0))
        
        if map50 >= threshold:
            # Promote to staging
            client.transition_model_version_stage(
                name=model_name,
                version=latest_version.version,
                stage=stage
            )
            print(f"✅ Model promoted to {stage} stage (mAP@50: {map50:.3f} >= {threshold})")
            return True
        else:
            print(f"❌ Model performance below threshold (mAP@50: {map50:.3f} < {threshold})")
            return False
            
    except Exception as e:
        print(f"❌ Error promoting model: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(description="Register YOLO model to MLflow")
    parser.add_argument("--model_path", default="models/best.onnx", 
                       help="Path to ONNX model file")
    parser.add_argument("--run_name", default="handsign-yolo", 
                       help="MLflow run name")
    parser.add_argument("--model_name", default="handsign-gesture-detector", 
                       help="Registered model name")
    parser.add_argument("--promote", action="store_true", 
                       help="Auto-promote model if performance is good")
    parser.add_argument("--promote_threshold", type=float, default=0.7, 
                       help="Minimum mAP@50 threshold for promotion")
    
    args = parser.parse_args()
    
    try:
        # Register model
        run_id = register_model(args.model_path, args.run_name, args.model_name)
        
        # Auto-promote if requested
        if args.promote:
            promote_model(args.model_name, run_id, "Staging", args.promote_threshold)
        
        print(f"\n🎉 Registration completed successfully!")
        
    except Exception as e:
        print(f"❌ Registration failed: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
