# tests/test_model_pipeline.py
import pytest
from pathlib import Path
from pipeline.model_pipeline.training import auto_training_flow
from pipeline.model_pipeline.validation import validate_model_performance

class TestModelPipeline:
    
    def test_model_training(self):
        """Test automated training pipeline"""
        result = auto_training_flow()
        assert "run_id" in result
        assert Path(result["model_path"]).exists()
        
    def test_model_validation(self):
        """Test model validation"""
        model_path = "runs/auto_train/latest/weights/best.pt"
        is_valid, message = validate_model_performance(model_path)
        assert isinstance(is_valid, bool)
        assert len(message) > 0
        
    def test_model_inference(self):
        """Test model inference"""
        from ultralytics import YOLO
        model = YOLO("models/best.onnx")
        
        test_image = "data/datasets/test/images"
        test_images = list(Path(test_image).glob("*.jpg"))[:3]
        
        for img in test_images:
            results = model(img)
            assert len(results) > 0