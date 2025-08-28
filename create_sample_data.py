#!/usr/bin/env python3
"""
Sample Data Generator for Testing Pipeline
Creates minimal dataset for pipeline testing
"""

from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont
import random

def create_sample_dataset():
    """Create sample hand sign dataset for testing"""
    print("📊 Creating Sample Dataset for Testing")
    print("=" * 50)
    
    # Create directories
    data_dir = Path("data/incoming")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Sample classes (subset for testing)
    test_classes = ["A", "B", "C", "D", "E"]
    
    for class_name in test_classes:
        class_dir = data_dir / class_name
        class_dir.mkdir(exist_ok=True)
        
        # Create 5 sample images per class
        for i in range(5):
            # Create a simple synthetic image
            img = Image.new('RGB', (640, 480), color=(random.randint(200, 255), random.randint(200, 255), random.randint(200, 255)))
            draw = ImageDraw.Draw(img)
            
            # Draw a simple shape representing the letter
            x, y = random.randint(100, 300), random.randint(100, 300)
            draw.rectangle([x, y, x+100, y+100], fill=(0, 0, 0))
            draw.text((x+20, y+20), class_name, fill=(255, 255, 255))
            
            # Save image
            img_path = class_dir / f"{class_name}_{i+1:03d}.jpg"
            img.save(img_path, "JPEG", quality=95)
            
            # Create YOLO format label
            label_path = class_dir / f"{class_name}_{i+1:03d}.txt"
            # Format: class_id center_x center_y width height (normalized)
            class_id = test_classes.index(class_name)
            center_x = (x + 50) / 640  # Normalize to image width
            center_y = (y + 50) / 480  # Normalize to image height
            width = 100 / 640
            height = 100 / 480
            
            with open(label_path, 'w') as f:
                f.write(f"{class_id} {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}\n")
        
        print(f"✅ Created {class_name}: 5 images + labels")
    
    # Create dataset metadata
    metadata = {
        "dataset_name": "handsign_test_dataset",
        "version": "1.0.0",
        "created_date": "2025-08-26",
        "classes": test_classes,
        "total_images": len(test_classes) * 5,
        "format": "YOLO",
        "image_size": [640, 480],
        "description": "Sample dataset for testing MLOps pipeline"
    }
    
    metadata_path = data_dir / "dataset_metadata.json"
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"✅ Dataset metadata saved: {metadata_path}")
    print(f"📈 Total: {len(test_classes)} classes, {len(test_classes) * 5} images")
    print(f"📁 Location: {data_dir}")
    
    return True

def create_model_config():
    """Create model configuration for testing"""
    print("\n🤖 Creating Model Configuration")
    print("=" * 50)
    
    model_dir = Path("ml/models")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    # Create a dummy model config
    model_config = {
        "model_name": "yolo11n.pt",
        "task": "detect",
        "classes": ["A", "B", "C", "D", "E"],
        "input_size": 640,
        "confidence": 0.25,
        "iou": 0.45,
        "trained": False,
        "test_mode": True
    }
    
    config_path = model_dir / "model_config.json"
    with open(config_path, 'w') as f:
        json.dump(model_config, f, indent=2)
    
    print(f"✅ Model config saved: {config_path}")
    return True

def main():
    """Create sample data for pipeline testing"""
    print("🎯 Sample Data Generator for MLOps Pipeline")
    print("=" * 70)
    
    try:
        # Create sample dataset
        dataset_success = create_sample_dataset()
        
        # Create model config
        model_success = create_model_config()
        
        if dataset_success and model_success:
            print("\n🎉 Sample data created successfully!")
            print("\n📋 Next steps:")
            print("1. Run: python test_pipeline.py")
            print("2. Run: python pipeline/master_orchestrator.py")
            return True
        else:
            print("\n❌ Failed to create sample data")
            return False
            
    except Exception as e:
        print(f"\n💥 Error creating sample data: {e}")
        return False

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
