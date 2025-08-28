# pipeline/data_pipeline/validation.py
"""
Data Validation Pipeline for Hand Sign Recognition
Comprehensive data quality checks and statistics
"""

from prefect import flow, task
from pathlib import Path
import yaml
import json
import pandas as pd
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

@task
def validate_dataset_structure(dataset_dir="data/datasets"):
    """Validate dataset directory structure"""
    dataset_path = Path(dataset_dir)
    
    required_structure = {
        'train': ['images', 'labels'],
        'valid': ['images', 'labels'], 
        'test': ['images', 'labels']
    }
    
    validation_results = {
        'structure_valid': True,
        'missing_dirs': [],
        'split_counts': {}
    }
    
    for split, subdirs in required_structure.items():
        for subdir in subdirs:
            dir_path = dataset_path / split / subdir
            
            if not dir_path.exists():
                validation_results['structure_valid'] = False
                validation_results['missing_dirs'].append(str(dir_path))
            else:
                # Count files in each directory
                if subdir == 'images':
                    count = len(list(dir_path.glob('*.jpg'))) + len(list(dir_path.glob('*.png')))
                else:  # labels
                    count = len(list(dir_path.glob('*.txt')))
                
                if split not in validation_results['split_counts']:
                    validation_results['split_counts'][split] = {}
                validation_results['split_counts'][split][subdir] = count
    
    return validation_results

@task
def validate_data_config(config_path="data/datasets/data.yaml"):
    """Validate data.yaml configuration"""
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        required_keys = ['train', 'val', 'nc', 'names']
        validation_results = {
            'config_valid': True,
            'missing_keys': [],
            'class_count_match': True,
            'config': config
        }
        
        # Check required keys
        for key in required_keys:
            if key not in config:
                validation_results['config_valid'] = False
                validation_results['missing_keys'].append(key)
        
        # Validate class count
        if 'nc' in config and 'names' in config:
            if config['nc'] != len(config['names']):
                validation_results['config_valid'] = False
                validation_results['class_count_match'] = False
        
        return validation_results
        
    except Exception as e:
        return {
            'config_valid': False,
            'error': str(e),
            'config': None
        }

@task
def analyze_image_properties(dataset_dir="data/datasets"):
    """Analyze image properties across dataset"""
    dataset_path = Path(dataset_dir)
    
    image_stats = {
        'total_images': 0,
        'dimensions': [],
        'file_sizes': [],
        'formats': {},
        'corrupted_images': []
    }
    
    for split in ['train', 'valid', 'test']:
        images_dir = dataset_path / split / 'images'
        
        if images_dir.exists():
            image_files = list(images_dir.glob('*.jpg')) + list(images_dir.glob('*.png'))
            
            for img_path in image_files:
                try:
                    with Image.open(img_path) as img:
                        # Collect dimension info
                        image_stats['dimensions'].append(img.size)
                        
                        # File size
                        file_size = img_path.stat().st_size
                        image_stats['file_sizes'].append(file_size)
                        
                        # Format
                        fmt = img.format
                        if fmt in image_stats['formats']:
                            image_stats['formats'][fmt] += 1
                        else:
                            image_stats['formats'][fmt] = 1
                        
                        image_stats['total_images'] += 1
                        
                except Exception as e:
                    image_stats['corrupted_images'].append({
                        'file': str(img_path),
                        'error': str(e)
                    })
    
    # Calculate statistics
    if image_stats['dimensions']:
        widths, heights = zip(*image_stats['dimensions'])
        image_stats['width_stats'] = {
            'min': min(widths),
            'max': max(widths),
            'mean': np.mean(widths),
            'std': np.std(widths)
        }
        image_stats['height_stats'] = {
            'min': min(heights),
            'max': max(heights),
            'mean': np.mean(heights),
            'std': np.std(heights)
        }
    
    if image_stats['file_sizes']:
        image_stats['size_stats'] = {
            'min_mb': min(image_stats['file_sizes']) / (1024*1024),
            'max_mb': max(image_stats['file_sizes']) / (1024*1024),
            'mean_mb': np.mean(image_stats['file_sizes']) / (1024*1024),
            'total_mb': sum(image_stats['file_sizes']) / (1024*1024)
        }
    
    return image_stats

@task
def analyze_label_distribution(dataset_dir="data/datasets"):
    """Analyze class distribution in labels"""
    dataset_path = Path(dataset_dir)
    
    class_distribution = {
        'total_annotations': 0,
        'class_counts': {},
        'split_distribution': {},
        'bbox_stats': []
    }
    
    for split in ['train', 'valid', 'test']:
        labels_dir = dataset_path / split / 'labels'
        split_class_counts = {}
        split_annotations = 0
        
        if labels_dir.exists():
            label_files = list(labels_dir.glob('*.txt'))
            
            for label_path in label_files:
                try:
                    with open(label_path, 'r') as f:
                        lines = f.readlines()
                    
                    for line in lines:
                        parts = line.strip().split()
                        if len(parts) == 5:
                            class_id = int(parts[0])
                            bbox_coords = [float(x) for x in parts[1:]]
                            
                            # Count classes
                            if class_id in class_distribution['class_counts']:
                                class_distribution['class_counts'][class_id] += 1
                            else:
                                class_distribution['class_counts'][class_id] = 1
                            
                            if class_id in split_class_counts:
                                split_class_counts[class_id] += 1
                            else:
                                split_class_counts[class_id] = 1
                            
                            # Collect bbox stats
                            class_distribution['bbox_stats'].append({
                                'class_id': class_id,
                                'width': bbox_coords[2],
                                'height': bbox_coords[3],
                                'area': bbox_coords[2] * bbox_coords[3]
                            })
                            
                            class_distribution['total_annotations'] += 1
                            split_annotations += 1
                            
                except Exception as e:
                    logger.warning(f"Error reading label file {label_path}: {e}")
        
        class_distribution['split_distribution'][split] = {
            'total_annotations': split_annotations,
            'class_counts': split_class_counts
        }
    
    return class_distribution

@task
def check_data_consistency(dataset_dir="data/datasets"):
    """Check consistency between images and labels"""
    dataset_path = Path(dataset_dir)
    
    consistency_results = {
        'orphaned_images': [],  # Images without labels
        'orphaned_labels': [],  # Labels without images
        'mismatched_counts': {},
        'empty_labels': []
    }
    
    for split in ['train', 'valid', 'test']:
        images_dir = dataset_path / split / 'images'
        labels_dir = dataset_path / split / 'labels'
        
        if images_dir.exists() and labels_dir.exists():
            image_files = {f.stem for f in images_dir.glob('*') if f.suffix in ['.jpg', '.png']}
            label_files = {f.stem for f in labels_dir.glob('*.txt')}
            
            # Find orphaned files
            orphaned_images = image_files - label_files
            orphaned_labels = label_files - image_files
            
            if orphaned_images:
                consistency_results['orphaned_images'].extend([
                    str(images_dir / f"{stem}.jpg") for stem in orphaned_images
                    if (images_dir / f"{stem}.jpg").exists()
                ] + [
                    str(images_dir / f"{stem}.png") for stem in orphaned_images
                    if (images_dir / f"{stem}.png").exists()
                ])
            
            if orphaned_labels:
                consistency_results['orphaned_labels'].extend([
                    str(labels_dir / f"{stem}.txt") for stem in orphaned_labels
                ])
            
            # Check for empty label files
            for label_file in labels_dir.glob('*.txt'):
                if label_file.stat().st_size == 0:
                    consistency_results['empty_labels'].append(str(label_file))
            
            consistency_results['mismatched_counts'][split] = {
                'images': len(image_files),
                'labels': len(label_files),
                'orphaned_images': len(orphaned_images),
                'orphaned_labels': len(orphaned_labels)
            }
    
    return consistency_results

@task
def generate_validation_report(structure_validation, config_validation, image_analysis, 
                              label_analysis, consistency_check, output_dir="validation_results"):
    """Generate comprehensive validation report"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Compile full report
    report = {
        'validation_timestamp': datetime.now().isoformat(),
        'dataset_structure': structure_validation,
        'data_config': config_validation,
        'image_analysis': image_analysis,
        'label_analysis': label_analysis,
        'consistency_check': consistency_check,
        'overall_status': 'PASSED'
    }
    
    # Determine overall validation status
    if not structure_validation.get('structure_valid', False):
        report['overall_status'] = 'FAILED'
    if not config_validation.get('config_valid', False):
        report['overall_status'] = 'FAILED'
    if image_analysis.get('corrupted_images', []):
        report['overall_status'] = 'WARNING'
    if consistency_check.get('orphaned_images', []) or consistency_check.get('orphaned_labels', []):
        report['overall_status'] = 'WARNING'
    
    # Save detailed report
    report_path = output_path / 'validation_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    # Generate summary
    summary = generate_validation_summary(report)
    summary_path = output_path / 'validation_summary.txt'
    with open(summary_path, 'w') as f:
        f.write(summary)
    
    logger.info(f"Validation report saved to {report_path}")
    logger.info(f"Validation summary saved to {summary_path}")
    
    return report

@task
def generate_validation_summary(report):
    """Generate human-readable validation summary"""
    summary = f"""
DATASET VALIDATION REPORT
========================
Generated: {report['validation_timestamp']}
Overall Status: {report['overall_status']}

DATASET STRUCTURE
-----------------
Structure Valid: {report['dataset_structure']['structure_valid']}
Missing Directories: {len(report['dataset_structure']['missing_dirs'])}

SPLIT COUNTS
------------
"""
    
    for split, counts in report['dataset_structure'].get('split_counts', {}).items():
        summary += f"{split.upper()}: {counts.get('images', 0)} images, {counts.get('labels', 0)} labels\n"
    
    summary += f"""
IMAGE ANALYSIS
--------------
Total Images: {report['image_analysis']['total_images']}
Corrupted Images: {len(report['image_analysis'].get('corrupted_images', []))}
"""
    
    if 'width_stats' in report['image_analysis']:
        ws = report['image_analysis']['width_stats']
        hs = report['image_analysis']['height_stats']
        summary += f"Dimensions: {ws['min']}x{hs['min']} to {ws['max']}x{hs['max']} (avg: {ws['mean']:.0f}x{hs['mean']:.0f})\n"
    
    summary += f"""
LABEL ANALYSIS
--------------
Total Annotations: {report['label_analysis']['total_annotations']}
Unique Classes: {len(report['label_analysis']['class_counts'])}

CONSISTENCY CHECK
-----------------
Orphaned Images: {len(report['consistency_check']['orphaned_images'])}
Orphaned Labels: {len(report['consistency_check']['orphaned_labels'])}
Empty Labels: {len(report['consistency_check']['empty_labels'])}
"""
    
    return summary

@flow(name="Data Validation Pipeline")
def data_validation_flow(dataset_dir="data/datasets"):
    """Complete data validation workflow"""
    logger.info("Starting data validation pipeline")
    
    # 1. Validate dataset structure
    structure_validation = validate_dataset_structure(dataset_dir)
    
    # 2. Validate data configuration
    config_validation = validate_data_config(f"{dataset_dir}/data.yaml")
    
    # 3. Analyze image properties
    image_analysis = analyze_image_properties(dataset_dir)
    
    # 4. Analyze label distribution
    label_analysis = analyze_label_distribution(dataset_dir)
    
    # 5. Check data consistency
    consistency_check = check_data_consistency(dataset_dir)
    
    # 6. Generate comprehensive report
    validation_report = generate_validation_report(
        structure_validation, config_validation, image_analysis,
        label_analysis, consistency_check
    )
    
    logger.info(f"Data validation completed with status: {validation_report['overall_status']}")
    
    return validation_report

if __name__ == "__main__":
    # Run validation
    result = data_validation_flow()
    print(f"Validation Status: {result['overall_status']}")
