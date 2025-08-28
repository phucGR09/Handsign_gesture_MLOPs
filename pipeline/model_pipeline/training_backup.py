# pipeline/model_pipeline/training.py
"""
Automated Training Pipeline for Hand Sign Recognition
Handles model training with MLflow tracking and optimization
"""

from prefect import flow, task
import mlflow
from ultralytics import YOLO
import yaml
import torch
import json
from pathlib import Path
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

@task
def load_training_config(config_path="ml/configs/train_config.yaml"):
    """Load training configuration"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded training config from {config_path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        # Return default config
        return {
            "data": "data/datasets/data.yaml",
            "epochs": 50,
            "batch": 16,
            "imgsz": 640,
            "device": 0 if torch.cuda.is_available() else "cpu"
        }
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

@task
def check_dataset_integrity(data_config_path):
    """Verify dataset integrity before training"""
    with open(data_config_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    checks = {}
    for split in ['train', 'val', 'test']:
        split_path = Path(data_config_path).parent / data_config[split]
        image_count = len(list(split_path.glob('*.jpg'))) + len(list(split_path.glob('*.png')))
        checks[split] = image_count
    
    return checks

@task
def auto_hyperparameter_tuning(dataset_size):
    """Dynamic hyperparameter selection based on dataset size"""
    if dataset_size < 500:
        return {
            "model": "yolo11n.pt",
            "epochs": 30,
            "batch": 8,
            "imgsz": 416,
            "lr0": 0.01
        }
    elif dataset_size < 2000:
        return {
            "model": "yolo11s.pt", 
            "epochs": 50,
            "batch": 16,
            "imgsz": 640,
            "lr0": 0.01
        }
    else:
        return {
            "model": "yolo11m.pt",
            "epochs": 100,
            "batch": 32,
            "imgsz": 640,
            "lr0": 0.008
        }

@task
def train_model_with_mlflow(config, run_name=None):
    """Train model with MLflow tracking"""
    if run_name is None:
        from datetime import datetime
        run_name = f"auto_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    with mlflow.start_run(run_name=run_name):
        # Log hyperparameters
        mlflow.log_params(config)
        
        # Initialize model
        model = YOLO(config['model'])
        
        # Train model
        results = model.train(
            data=config['data'],
            epochs=config['epochs'],
            batch=config['batch'],
            imgsz=config['imgsz'],
            lr0=config['lr0'],
            device=config.get('device', 0),
            project="runs/auto_train",
            name=run_name,
            save=True,
            plots=True
        )
        
        # Log metrics
        metrics = results.results_dict
        mlflow.log_metrics({
            "mAP50": metrics.get('metrics/mAP50(B)', 0),
            "mAP50-95": metrics.get('metrics/mAP50-95(B)', 0),
            "precision": metrics.get('metrics/precision(B)', 0),
            "recall": metrics.get('metrics/recall(B)', 0),
            "fitness": metrics.get('fitness', 0)
        })
        
        # Log artifacts
        mlflow.log_artifacts(f"runs/auto_train/{run_name}/weights")
        mlflow.log_artifacts(f"runs/auto_train/{run_name}")
        
        return {
            "run_id": mlflow.active_run().info.run_id,
            "model_path": f"runs/auto_train/{run_name}/weights/best.pt",
            "metrics": metrics
        }

@flow(name="Automated Training Pipeline") 
def auto_training_flow():
    """Complete automated training workflow"""
    
    # 1. Load configuration
    config = load_training_config()
    
    # 2. Check dataset
    dataset_stats = check_dataset_integrity(config['data'])
    total_samples = sum(dataset_stats.values())
    
    if total_samples < 100:
        return "Dataset too small for training"
    
    # 3. Auto-tune hyperparameters
    optimized_config = auto_hyperparameter_tuning(total_samples)
    config.update(optimized_config)
    
    # 4. Train model
    training_results = train_model_with_mlflow(config)
    
    return training_results