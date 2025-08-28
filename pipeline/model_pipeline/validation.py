# pipeline/model_pipeline/validation.py
from prefect import task
import json

@task
def validate_model_performance(model_path, baseline_metrics_path="models/baseline_metrics.json"):
    """Validate new model against baseline"""
    from ultralytics import YOLO
    
    # Load model and evaluate
    model = YOLO(model_path)
    results = model.val(data="data/datasets/data.yaml")
    
    current_metrics = {
        "mAP50": results.box.map50,
        "mAP50-95": results.box.map,
        "precision": results.box.mp,
        "recall": results.box.mr
    }
    
    # Load baseline metrics
    try:
        with open(baseline_metrics_path, 'r') as f:
            baseline_metrics = json.load(f)
    except FileNotFoundError:
        # First model becomes baseline
        with open(baseline_metrics_path, 'w') as f:
            json.dump(current_metrics, f)
        return True, "First model set as baseline"
    
    # Compare against baseline
    improvement_threshold = 0.02  # 2% improvement required
    
    if current_metrics["mAP50"] > baseline_metrics["mAP50"] + improvement_threshold:
        # Update baseline
        with open(baseline_metrics_path, 'w') as f:
            json.dump(current_metrics, f)
        return True, f"Model improved by {(current_metrics['mAP50'] - baseline_metrics['mAP50'])*100:.2f}%"
    
    return False, "Model does not meet improvement threshold"

@task
def model_safety_checks(model_path):
    """Perform safety checks on model"""
    import torch
    
    try:
        # Load model
        model = YOLO(model_path)
        
        # Check model size
        model_size_mb = Path(model_path).stat().st_size / (1024 * 1024)
        if model_size_mb > 500:  # 500MB limit
            return False, f"Model too large: {model_size_mb:.1f}MB"
        
        # Test inference
        test_image = "data/datasets/test/images"
        test_images = list(Path(test_image).glob("*.jpg"))[:5]
        
        for img_path in test_images:
            results = model(img_path)
            if len(results) == 0:
                return False, "Model failed inference test"
        
        return True, "All safety checks passed"
        
    except Exception as e:
        return False, f"Safety check failed: {str(e)}"