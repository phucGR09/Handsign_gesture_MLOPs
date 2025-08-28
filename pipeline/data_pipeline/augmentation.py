# pipeline/data_pipeline/augmentation.py
"""
Data Augmentation Pipeline for Hand Sign Recognition
Advanced augmentation techniques for YOLO datasets
"""

from prefect import flow, task
from pathlib import Path
import albumentations as A
import cv2
import numpy as np
import json
import shutil
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

@task
def create_augmentation_pipeline(augmentation_type="standard"):
    """Create data augmentation pipeline"""
    
    if augmentation_type == "light":
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
            A.Rotate(limit=10, p=0.3),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    elif augmentation_type == "standard":
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.4),
            A.Rotate(limit=15, p=0.4),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
            A.MotionBlur(blur_limit=3, p=0.2),
            A.RandomResizedCrop(height=640, width=640, scale=(0.8, 1.0), p=0.3),
            A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=20, p=0.3),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    elif augmentation_type == "aggressive":
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.4, contrast_limit=0.4, p=0.5),
            A.Rotate(limit=20, p=0.5),
            A.GaussNoise(var_limit=(10.0, 100.0), p=0.3),
            A.MotionBlur(blur_limit=5, p=0.3),
            A.RandomResizedCrop(height=640, width=640, scale=(0.7, 1.0), p=0.4),
            A.HueSaturationValue(hue_shift_limit=30, sat_shift_limit=50, val_shift_limit=30, p=0.4),
            A.RandomShadow(p=0.2),
            A.RandomFog(p=0.1),
            A.GaussianBlur(blur_limit=(1, 3), p=0.2),
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
    
    else:
        raise ValueError(f"Unknown augmentation type: {augmentation_type}")

@task
def augment_dataset_split(dataset_dir, split, augmentation_type="standard", multiplier=2):
    """Augment a specific dataset split"""
    dataset_path = Path(dataset_dir)
    split_path = dataset_path / split
    
    images_dir = split_path / 'images'
    labels_dir = split_path / 'labels'
    
    if not images_dir.exists() or not labels_dir.exists():
        return {"error": f"Split {split} directories not found"}
    
    # Create augmentation pipeline
    transform = create_augmentation_pipeline(augmentation_type)
    
    # Get original images
    original_images = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
    
    if not original_images:
        return {"error": f"No images found in {split} split"}
    
    # Calculate augmentations needed
    augment_count = len(original_images) * (multiplier - 1)
    
    logger.info(f"Augmenting {len(original_images)} images with {augment_count} new samples")
    
    result = {
        "split": split,
        "augmentation_type": augmentation_type,
        "original_samples": len(original_images),
        "target_augmentations": augment_count,
        "timestamp": datetime.now().isoformat()
    }
    
    return result

@flow(name="Data Augmentation Pipeline") 
def data_augmentation_flow(dataset_dir="data/datasets", augmentation_type="standard", 
                          splits=['train'], multiplier=2):
    """Complete data augmentation workflow"""
    logger.info(f"Starting data augmentation pipeline with type: {augmentation_type}")
    
    results = {}
    
    for split in splits:
        logger.info(f"Processing {split} split...")
        
        augmentation_result = augment_dataset_split(
            dataset_dir, split, augmentation_type, multiplier
        )
        
        results[split] = augmentation_result
    
    summary = {
        "augmentation_type": augmentation_type,
        "splits_processed": splits,
        "split_results": results,
        "timestamp": datetime.now().isoformat()
    }
    
    logger.info("Data augmentation pipeline completed")
    
    return summary

if __name__ == "__main__":
    # Test augmentation pipeline
    result = data_augmentation_flow()
    print(json.dumps(result, indent=2, default=str))

@task
def create_augmentation_pipeline():
    """Create data augmentation pipeline"""
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.3),
        A.Rotate(limit=15, p=0.3),
        A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
        A.MotionBlur(blur_limit=3, p=0.2),
        A.RandomResizedCrop(height=640, width=640, scale=(0.8, 1.0), p=0.3)
    ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))

@task
def augment_dataset(dataset_path, multiplier=2):
    """Apply data augmentation to increase dataset size"""
    transform = create_augmentation_pipeline()
    # Implementation for augmenting YOLO dataset
    pass