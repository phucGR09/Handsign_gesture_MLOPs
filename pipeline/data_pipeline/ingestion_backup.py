# pipeline/data_pipeline/ingestion.py
"""
Data Ingestion Pipeline for Hand Sign Recognition
Handles data collection, validation, and organization
"""

from prefect import flow, task
from pathlib import Path
import shutil
import yaml
import json
from datetime import datetime
from PIL import Image
import pandas as pd
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@task
def scan_incoming_data(incoming_dir="data/incoming"):
    """Scan for new data uploads"""
    incoming_path = Path(incoming_dir)
    incoming_path.mkdir(parents=True, exist_ok=True)
    
    new_images = list(incoming_path.glob("**/*.jpg")) + list(incoming_path.glob("**/*.png"))
    new_labels = list(incoming_path.glob("**/*.txt"))
    
    logger.info(f"Found {len(new_images)} images and {len(new_labels)} labels")
    
    return {
        "images": new_images,
        "labels": new_labels,
        "count": len(new_images),
        "timestamp": datetime.now().isoformat()
    }

@task
def validate_image_quality(image_path, min_size=(224, 224), max_size=(4096, 4096)):
    """Validate individual image quality"""
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            
            # Check size constraints
            if width < min_size[0] or height < min_size[1]:
                return False, f"Image too small: {width}x{height}"
            if width > max_size[0] or height > max_size[1]:
                return False, f"Image too large: {width}x{height}"
            
            # Check format
            if img.format not in ['JPEG', 'PNG']:
                return False, f"Invalid format: {img.format}"
            
            # Check if image is corrupted
            img.verify()
                
            return True, "Valid"
    except Exception as e:
        return False, f"Error: {str(e)}"

@task
def validate_yolo_labels(label_path, num_classes=28):
    """Validate YOLO format labels"""
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
            
        if not lines:  # Empty file is valid
            return True, "Empty label file"
            
        for line_num, line in enumerate(lines):
            parts = line.strip().split()
            if len(parts) != 5:  # class_id x_center y_center width height
                return False, f"Line {line_num + 1}: Invalid YOLO format (expected 5 values)"
                
            try:
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
            except ValueError:
                return False, f"Line {line_num + 1}: Invalid numeric values"
                
            if class_id >= num_classes or class_id < 0:
                return False, f"Line {line_num + 1}: Invalid class_id: {class_id}"
                
            # Validate coordinates [0, 1]
            if any(x < 0 or x > 1 for x in coords):
                return False, f"Line {line_num + 1}: Coordinates out of range [0,1]"
                
        return True, "Valid"
    except Exception as e:
        return False, f"Error: {str(e)}"

@task
def filter_valid_data(incoming_data):
    """Filter and validate all incoming data"""
    validated_data = {'images': [], 'labels': [], 'errors': []}
    
    for img_path in incoming_data['images']:
        # Validate image
        is_img_valid, img_msg = validate_image_quality(img_path)
        
        if is_img_valid:
            # Check for corresponding label
            label_path = img_path.with_suffix('.txt')
            
            if label_path.exists():
                is_label_valid, label_msg = validate_yolo_labels(label_path)
                
                if is_label_valid:
                    validated_data['images'].append(img_path)
                    validated_data['labels'].append(label_path)
                else:
                    validated_data['errors'].append({
                        'file': str(label_path),
                        'error': label_msg
                    })
            else:
                # Image without label - skip
                validated_data['errors'].append({
                    'file': str(img_path),
                    'error': 'No corresponding label file'
                })
        else:
            validated_data['errors'].append({
                'file': str(img_path),
                'error': img_msg
            })
    
    logger.info(f"Validated {len(validated_data['images'])} valid samples")
    logger.info(f"Found {len(validated_data['errors'])} errors")
    
    return validated_data

@task
def organize_dataset(validated_data, dataset_dir="data/datasets"):
    """Organize validated data into train/val/test splits"""
    import random
    random.seed(42)
    
    dataset_path = Path(dataset_dir)
    
    # Create directories
    for split in ['train', 'valid', 'test']:
        (dataset_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (dataset_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Get existing data counts
    existing_counts = {}
    for split in ['train', 'valid', 'test']:
        existing_counts[split] = len(list((dataset_path / split / 'images').glob('*')))
    
    # Split new data (80/15/5)
    images = validated_data['images']
    random.shuffle(images)
    
    if len(images) == 0:
        return {"message": "No valid images to organize", "counts": existing_counts}
    
    train_size = int(0.8 * len(images))
    val_size = int(0.15 * len(images))
    
    splits = {
        'train': images[:train_size],
        'valid': images[train_size:train_size + val_size],
        'test': images[train_size + val_size:]
    }
    
    # Copy files to respective splits
    copied_counts = {'train': 0, 'valid': 0, 'test': 0}
    
    for split_name, image_files in splits.items():
        for img_path in image_files:
            label_path = img_path.with_suffix('.txt')
            
            # Generate unique filename to avoid conflicts
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            new_name = f"{img_path.stem}_{timestamp}{img_path.suffix}"
            
            # Copy image and label
            dst_img = dataset_path / split_name / 'images' / new_name
            dst_label = dataset_path / split_name / 'labels' / f"{Path(new_name).stem}.txt"
            
            shutil.copy2(img_path, dst_img)
            if label_path.exists():
                shutil.copy2(label_path, dst_label)
            
            copied_counts[split_name] += 1
    
    return {
        "message": f"Organized {len(images)} new samples",
        "new_counts": copied_counts,
        "total_counts": {k: existing_counts[k] + copied_counts[k] for k in existing_counts}
    }

@task
def cleanup_incoming_data(validated_data, archive_dir="data/archive"):
    """Archive processed incoming data"""
    archive_path = Path(archive_dir)
    archive_path.mkdir(parents=True, exist_ok=True)
    
    # Create timestamped archive folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_archive = archive_path / f"session_{timestamp}"
    session_archive.mkdir(exist_ok=True)
    
    # Move processed files to archive
    all_files = validated_data['images'] + validated_data['labels']
    
    for file_path in all_files:
        if file_path.exists():
            shutil.move(str(file_path), str(session_archive / file_path.name))
    
    # Save processing report
    report = {
        'timestamp': timestamp,
        'processed_files': len(all_files),
        'valid_samples': len(validated_data['images']),
        'errors': validated_data['errors']
    }
    
    with open(session_archive / 'processing_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"Archived {len(all_files)} files to {session_archive}")
    
    return str(session_archive)

@flow(name="Data Ingestion Pipeline")
def data_ingestion_flow(incoming_dir="data/incoming"):
    """Complete data ingestion workflow"""
    logger.info("Starting data ingestion pipeline")
    
    # 1. Scan incoming data
    incoming_data = scan_incoming_data(incoming_dir)
    
    if incoming_data['count'] == 0:
        logger.info("No new data found")
        return {"status": "success", "message": "No new data found"}
    
    # 2. Validate data quality
    validated_data = filter_valid_data(incoming_data)
    
    if len(validated_data['images']) == 0:
        logger.warning("No valid data after validation")
        return {"status": "warning", "message": "No valid data after validation", "errors": validated_data['errors']}
    
    # 3. Organize dataset
    organization_result = organize_dataset(validated_data)
    
    # 4. Cleanup and archive
    archive_path = cleanup_incoming_data(validated_data)
    
    result = {
        "status": "success",
        "message": f"Successfully processed {len(validated_data['images'])} samples",
        "organization": organization_result,
        "archive_path": archive_path,
        "errors": validated_data['errors'],
        "timestamp": datetime.now().isoformat()
    }
    
    logger.info(f"Data ingestion completed: {result['message']}")
    
    return result

if __name__ == "__main__":
    # Test the pipeline
    result = data_ingestion_flow()
    print(json.dumps(result, indent=2, default=str))
    incoming_path = Path(incoming_dir)
    new_images = list(incoming_path.glob("**/*.jpg")) + list(incoming_path.glob("**/*.png"))
    new_labels = list(incoming_path.glob("**/*.txt"))
    
    return {
        "images": new_images,
        "labels": new_labels,
        "count": len(new_images)
    }

@task
def validate_image_quality(image_path, min_size=(224, 224), max_size=(4096, 4096)):
    """Validate individual image quality"""
    from PIL import Image
    
    try:
        with Image.open(image_path) as img:
            width, height = img.size
            
            # Check size constraints
            if width < min_size[0] or height < min_size[1]:
                return False, "Image too small"
            if width > max_size[0] or height > max_size[1]:
                return False, "Image too large"
            
            # Check format
            if img.format not in ['JPEG', 'PNG']:
                return False, "Invalid format"
                
            return True, "Valid"
    except Exception as e:
        return False, f"Error: {str(e)}"

@task
def validate_yolo_labels(label_path, num_classes=28):
    """Validate YOLO format labels"""
    try:
        with open(label_path, 'r') as f:
            lines = f.readlines()
            
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:  # class_id x_center y_center width height
                return False, "Invalid YOLO format"
                
            class_id = int(parts[0])
            if class_id >= num_classes:
                return False, f"Invalid class_id: {class_id}"
                
            # Validate coordinates [0, 1]
            coords = [float(x) for x in parts[1:]]
            if any(x < 0 or x > 1 for x in coords):
                return False, "Coordinates out of range"
                
        return True, "Valid"
    except Exception as e:
        return False, f"Error: {str(e)}"

@task
def organize_dataset(validated_data, dataset_dir="data/datasets"):
    """Organize validated data into train/val/test splits"""
    import random
    random.seed(42)
    
    dataset_path = Path(dataset_dir)
    
    # Create directories
    for split in ['train', 'valid', 'test']:
        (dataset_path / split / 'images').mkdir(parents=True, exist_ok=True)
        (dataset_path / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Split data (80/15/5)
    images = validated_data['images']
    random.shuffle(images)
    
    train_size = int(0.8 * len(images))
    val_size = int(0.15 * len(images))
    
    splits = {
        'train': images[:train_size],
        'valid': images[train_size:train_size + val_size],
        'test': images[train_size + val_size:]
    }
    
    # Copy files to respective splits
    for split_name, image_files in splits.items():
        for img_path in image_files:
            label_path = img_path.with_suffix('.txt')
            
            # Copy image and label
            shutil.copy2(img_path, dataset_path / split_name / 'images')
            if label_path.exists():
                shutil.copy2(label_path, dataset_path / split_name / 'labels')
    
    return len(images)

@flow(name="Data Ingestion Pipeline")
def data_ingestion_flow():
    """Complete data ingestion workflow"""
    # 1. Scan incoming data
    incoming_data = scan_incoming_data()
    
    if incoming_data['count'] == 0:
        return "No new data found"
    
    # 2. Validate data quality
    validated_data = {'images': [], 'labels': []}
    
    for img_path in incoming_data['images']:
        is_valid, msg = validate_image_quality(img_path)
        if is_valid:
            label_path = img_path.with_suffix('.txt')
            if label_path.exists():
                is_label_valid, _ = validate_yolo_labels(label_path)
                if is_label_valid:
                    validated_data['images'].append(img_path)
                    validated_data['labels'].append(label_path)
    
    # 3. Organize dataset
    total_samples = organize_dataset(validated_data)
    
    return f"Processed {total_samples} samples successfully"