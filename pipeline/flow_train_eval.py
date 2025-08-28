from prefect import flow, task
import subprocess
import json
import mlflow
import pandas as pd
from pathlib import Path

@task
def dvc_repro_stage(stage: str):
    """Run specific DVC stage"""
    result = subprocess.run([
        "D:/LEARNING/CODE/handsign-mlops/env/Scripts/python.exe", 
        "-m", "dvc", "repro", stage
    ], check=True, capture_output=True, text=True)
    return f"Stage {stage} completed successfully"

@task
def read_yolo_metrics(results_path="ml/runs/last/results.csv"):
    """Read YOLO training metrics"""
    if Path(results_path).exists():
        df = pd.read_csv(results_path)
        # Get final epoch metrics
        final_metrics = df.iloc[-1].to_dict()
        return final_metrics
    return {}

@task
def read_eval_metrics(eval_path="ml/runs/predict/hand_sign_eval/results.txt"):
    """Read evaluation metrics from prediction results"""
    try:
        # Parse YOLO prediction results
        metrics = {}
        if Path(eval_path).exists():
            # For now, return basic info - can be enhanced based on actual output format
            metrics["predictions_completed"] = True
            metrics["eval_output_path"] = str(eval_path)
        return metrics
    except Exception as e:
        print(f"Error reading eval metrics: {e}")
        return {}

@task
def mlflow_log_metrics(train_metrics: dict, eval_metrics: dict):
    """Log metrics to MLflow"""
    mlflow.set_tracking_uri("http://localhost:5000")
    
    with mlflow.start_run(run_name="handsign-training"):
        # Log training metrics
        for key, value in train_metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f"train_{key}", value)
        
        # Log evaluation metrics  
        for key, value in eval_metrics.items():
            if isinstance(value, (int, float)):
                mlflow.log_metric(f"eval_{key}", value)
        
        # Log model
        if Path("models/best.onnx").exists():
            mlflow.log_artifact("models/best.onnx")
    
    return "Metrics logged to MLflow"

@task
def promote_model(train_metrics: dict, threshold=0.7):
    """Promote model if performance meets threshold"""
    map50 = train_metrics.get("metrics/mAP50(B)", 0)
    
    if map50 >= threshold:
        mlflow.set_tracking_uri("http://localhost:5000")
        
        # The registration process will handle promotion
        try:
            return f"Model meets promotion criteria (mAP@50: {map50:.3f} >= {threshold})"
        except Exception as e:
            return f"Promotion preparation failed: {str(e)}"
    else:
        return f"Model performance below threshold (mAP@50: {map50:.3f} < {threshold})"

@flow(name="Handsign Training Pipeline")
def train_eval_register_flow():
    """Complete MLOps pipeline for handsign model"""
    
    # Stage 1: Train model
    train_result = dvc_repro_stage("train")
    print(train_result)
    
    # Stage 2: Evaluate model
    eval_result = dvc_repro_stage("eval")
    print(eval_result)
    
    # Stage 3: Export to ONNX
    export_result = dvc_repro_stage("export")
    print(export_result)
    
    # Stage 4: Read metrics
    train_metrics = read_yolo_metrics()
    eval_metrics = read_eval_metrics()
    
    # Stage 5: Log to MLflow
    mlflow_result = mlflow_log_metrics(train_metrics, eval_metrics)
    print(mlflow_result)
    
    # Stage 6: Register model
    register_result = dvc_repro_stage("register")
    print(register_result)
    
    # Stage 7: Promote if good
    promotion_result = promote_model(train_metrics)
    print(promotion_result)
    
    return {
        "train_metrics": train_metrics,
        "eval_metrics": eval_metrics,
        "promotion_status": promotion_result
    }

@flow(name="Inference Only")
def inference_only_flow():
    """Pipeline for inference with existing model"""
    
    # Export existing best.pt to ONNX if needed
    if Path("ml/runs/last/weights/best.pt").exists():
        export_result = dvc_repro_stage("export")
        print(export_result)
        return "Model ready for inference"
    else:
        return "No trained model found. Run training pipeline first."

if __name__ == "__main__":
    # Check if we have existing model
    if Path("ml/runs/last/weights/best.pt").exists():
        print("Existing model found. Running inference pipeline...")
        result = inference_only_flow()
    else:
        print("No existing model. Running full training pipeline...")
        result = train_eval_register_flow()
    
    print(f"Pipeline result: {result}")
