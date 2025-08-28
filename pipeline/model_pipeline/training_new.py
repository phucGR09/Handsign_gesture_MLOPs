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
import os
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

@task
def check_dataset_integrity(data_config_path):
    """Verify dataset integrity before training"""
    try:
        with open(data_config_path, 'r') as f:
            data_config = yaml.safe_load(f)
        
        checks = {}
        dataset_root = Path(data_config_path).parent
        
        for split in ['train', 'val', 'test']:
            if split in data_config:
                # Handle relative paths
                split_path = data_config[split]
                if not Path(split_path).is_absolute():
                    split_path = dataset_root / split_path
                else:
                    split_path = Path(split_path)
                
                if split_path.exists():
                    image_count = len(list(split_path.glob('*.jpg'))) + len(list(split_path.glob('*.png')))
                    checks[split] = image_count
                else:
                    logger.warning(f"Split path not found: {split_path}")
                    checks[split] = 0
        
        logger.info(f"Dataset integrity check: {checks}")
        return checks
        
    except Exception as e:
        logger.error(f"Dataset integrity check failed: {e}")
        return {"error": str(e)}

@task
def auto_hyperparameter_tuning(dataset_size, available_memory_gb=None):
    """Dynamic hyperparameter selection based on dataset size and resources"""
    
    # Auto-detect GPU memory if not provided
    if available_memory_gb is None and torch.cuda.is_available():
        available_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    elif available_memory_gb is None:
        available_memory_gb = 4  # Default for CPU
    
    # Base configuration
    config = {
        "model": "yolo11n.pt",
        "epochs": 50,
        "batch": 16,
        "imgsz": 640,
        "lr0": 0.01,
        "weight_decay": 0.0005,
        "momentum": 0.937,
        "patience": 100,
        "save_period": 10
    }
    
    # Adjust based on dataset size
    if dataset_size < 500:
        config.update({
            "model": "yolo11n.pt",
            "epochs": 30,
            "batch": 8,
            "imgsz": 416,
            "lr0": 0.01
        })
    elif dataset_size < 2000:
        config.update({
            "model": "yolo11s.pt", 
            "epochs": 50,
            "batch": 16,
            "imgsz": 640,
            "lr0": 0.01
        })
    elif dataset_size < 5000:
        config.update({
            "model": "yolo11m.pt",
            "epochs": 100,
            "batch": 32,
            "imgsz": 640,
            "lr0": 0.008
        })
    else:
        config.update({
            "model": "yolo11l.pt",
            "epochs": 150,
            "batch": 64,
            "imgsz": 640,
            "lr0": 0.005
        })
    
    # Adjust batch size based on available memory
    if available_memory_gb < 4:
        config["batch"] = min(config["batch"], 8)
    elif available_memory_gb < 8:
        config["batch"] = min(config["batch"], 16)
    elif available_memory_gb < 12:
        config["batch"] = min(config["batch"], 32)
    
    logger.info(f"Auto-tuned config for {dataset_size} samples, {available_memory_gb:.1f}GB memory: {config}")
    
    return config

@task
def setup_mlflow_experiment(experiment_name="handsign-training"):
    """Setup MLflow experiment for tracking"""
    try:
        # Set MLflow tracking URI if not already set
        if not mlflow.get_tracking_uri():
            mlflow.set_tracking_uri("http://localhost:5000")
        
        # Create or get experiment
        experiment = mlflow.get_experiment_by_name(experiment_name)
        if experiment is None:
            experiment_id = mlflow.create_experiment(experiment_name)
            logger.info(f"Created new MLflow experiment: {experiment_name}")
        else:
            experiment_id = experiment.experiment_id
            logger.info(f"Using existing MLflow experiment: {experiment_name}")
        
        mlflow.set_experiment(experiment_name)
        return experiment_id
        
    except Exception as e:
        logger.warning(f"MLflow setup failed: {e}")
        return None

@task
def train_model_with_mlflow(config, run_name=None):
    """Train model with comprehensive MLflow tracking"""
    if run_name is None:
        run_name = f"auto_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    try:
        with mlflow.start_run(run_name=run_name):
            # Log hyperparameters
            mlflow.log_params(config)
            
            # Log system info
            system_info = {
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
                "python_version": f"{torch.__version__}",
                "ultralytics_device": config.get('device', 'cpu')
            }
            mlflow.log_params(system_info)
            
            # Initialize model
            model = YOLO(config['model'])
            
            # Log model architecture info
            model_info = {
                "model_type": config['model'],
                "total_params": sum(p.numel() for p in model.model.parameters()),
                "trainable_params": sum(p.numel() for p in model.model.parameters() if p.requires_grad)
            }
            mlflow.log_params(model_info)
            
            # Train model
            logger.info(f"Starting training with config: {config}")
            
            results = model.train(
                data=config['data'],
                epochs=config['epochs'],
                batch=config['batch'],
                imgsz=config['imgsz'],
                lr0=config['lr0'],
                weight_decay=config.get('weight_decay', 0.0005),
                momentum=config.get('momentum', 0.937),
                device=config.get('device', 0),
                project="runs/auto_train",
                name=run_name,
                save=True,
                plots=True,
                patience=config.get('patience', 100),
                save_period=config.get('save_period', 10),
                verbose=True
            )
            
            # Extract and log metrics
            if hasattr(results, 'results_dict'):
                metrics = results.results_dict
            else:
                # Fallback metric extraction
                metrics = {}
            
            # Log training metrics
            final_metrics = {
                "mAP50": metrics.get('metrics/mAP50(B)', 0),
                "mAP50-95": metrics.get('metrics/mAP50-95(B)', 0),
                "precision": metrics.get('metrics/precision(B)', 0),
                "recall": metrics.get('metrics/recall(B)', 0),
                "fitness": metrics.get('fitness', 0),
                "training_time": metrics.get('train/time', 0)
            }
            
            mlflow.log_metrics(final_metrics)
            
            # Log training artifacts
            run_dir = f"runs/auto_train/{run_name}"
            if Path(run_dir).exists():
                mlflow.log_artifacts(run_dir, "training_artifacts")
                
                # Log specific important files
                weights_dir = f"{run_dir}/weights"
                if Path(weights_dir).exists():
                    mlflow.log_artifacts(weights_dir, "model_weights")
            
            # Return comprehensive results
            training_results = {
                "run_id": mlflow.active_run().info.run_id,
                "run_name": run_name,
                "model_path": f"{run_dir}/weights/best.pt",
                "metrics": final_metrics,
                "config": config,
                "status": "completed",
                "timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"Training completed successfully: {final_metrics}")
            
            return training_results
            
    except Exception as e:
        logger.error(f"Training failed: {e}")
        
        # Log failure to MLflow if possible
        try:
            if mlflow.active_run():
                mlflow.log_param("training_status", "failed")
                mlflow.log_param("error_message", str(e))
        except:
            pass
        
        return {
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@task
def validate_training_output(training_results):
    """Validate training output and model file"""
    if training_results.get("status") != "completed":
        return False, f"Training not completed: {training_results.get('error', 'Unknown error')}"
    
    model_path = training_results.get("model_path")
    
    if not model_path or not Path(model_path).exists():
        return False, f"Model file not found: {model_path}"
    
    # Check model file size (should be > 1MB for YOLOv11)
    model_size_mb = Path(model_path).stat().st_size / (1024 * 1024)
    if model_size_mb < 1:
        return False, f"Model file too small: {model_size_mb:.2f}MB"
    
    # Validate metrics
    metrics = training_results.get("metrics", {})
    if metrics.get("mAP50", 0) < 0.1:
        return False, f"mAP50 too low: {metrics.get('mAP50', 0)}"
    
    logger.info(f"Training validation passed: {model_size_mb:.2f}MB model with mAP50={metrics.get('mAP50', 0):.3f}")
    
    return True, "Training validation successful"

@flow(name="Automated Training Pipeline") 
def auto_training_flow(config_path="ml/configs/train_config.yaml"):
    """Complete automated training workflow"""
    logger.info("Starting automated training pipeline")
    
    # 1. Load configuration
    config = load_training_config(config_path)
    
    # 2. Check dataset integrity
    dataset_stats = check_dataset_integrity(config['data'])
    
    if "error" in dataset_stats:
        logger.error(f"Dataset check failed: {dataset_stats['error']}")
        return {"status": "failed", "error": "Dataset integrity check failed"}
    
    total_samples = sum(dataset_stats.values())
    
    if total_samples < 50:
        logger.error(f"Dataset too small: {total_samples} samples")
        return {"status": "failed", "error": f"Dataset too small: {total_samples} samples"}
    
    # 3. Setup MLflow experiment
    experiment_id = setup_mlflow_experiment()
    
    # 4. Auto-tune hyperparameters
    optimized_config = auto_hyperparameter_tuning(total_samples)
    config.update(optimized_config)
    
    # 5. Train model
    training_results = train_model_with_mlflow(config)
    
    # 6. Validate training output
    is_valid, validation_msg = validate_training_output(training_results)
    
    if not is_valid:
        logger.error(f"Training validation failed: {validation_msg}")
        training_results["validation_status"] = "failed"
        training_results["validation_message"] = validation_msg
    else:
        logger.info(f"Training validation passed: {validation_msg}")
        training_results["validation_status"] = "passed"
        training_results["validation_message"] = validation_msg
    
    # 7. Generate summary
    summary = {
        "pipeline_status": "completed",
        "dataset_stats": dataset_stats,
        "total_samples": total_samples,
        "final_config": config,
        "training_results": training_results,
        "mlflow_experiment_id": experiment_id,
        "timestamp": datetime.now().isoformat()
    }
    
    logger.info(f"Training pipeline completed with status: {training_results.get('status', 'unknown')}")
    
    return summary

if __name__ == "__main__":
    # Test training pipeline
    result = auto_training_flow()
    print(json.dumps(result, indent=2, default=str))
