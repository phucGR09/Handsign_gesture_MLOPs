#!/usr/bin/env python3
"""
Model Evaluation Script for Hand Sign Recognition
Evaluates YOLOv11 model performance on test dataset
"""

import os
import sys
import json
import yaml
import torch
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

class ModelEvaluator:
    def __init__(self, model_path, data_config_path, output_dir="evaluation_results"):
        """
        Initialize model evaluator
        
        Args:
            model_path (str): Path to trained model (.pt file)
            data_config_path (str): Path to data.yaml config
            output_dir (str): Directory to save evaluation results
        """
        self.model_path = model_path
        self.data_config_path = data_config_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Load model
        print(f"Loading model from: {model_path}")
        self.model = YOLO(model_path)
        
        # Load data config
        with open(data_config_path, 'r') as f:
            self.data_config = yaml.safe_load(f)
        
        self.class_names = self.data_config['names']
        self.num_classes = self.data_config['nc']
        
        print(f"Model loaded successfully!")
        print(f"Number of classes: {self.num_classes}")
        print(f"Class names: {self.class_names}")
    
    def evaluate_on_test_set(self):
        """
        Evaluate model on test dataset
        """
        print("\n🔍 Evaluating model on test set...")
        
        # Run validation on test set
        test_path = self.data_config.get('test', self.data_config.get('val'))
        if not test_path:
            print("❌ No test/validation path found in data config")
            return None
        
        # Validate model
        results = self.model.val(
            data=self.data_config_path,
            split='test' if 'test' in self.data_config else 'val',
            save_json=True,
            save_hybrid=True,
            plots=True,
            verbose=True
        )
        
        # Extract metrics
        metrics = {
            'mAP50': float(results.box.map50),
            'mAP50-95': float(results.box.map),
            'precision': float(results.box.mp),
            'recall': float(results.box.mr),
            'fitness': float(results.fitness)
        }
        
        # Per-class metrics
        if hasattr(results.box, 'maps'):
            per_class_map = results.box.maps
            class_metrics = {}
            for i, class_name in enumerate(self.class_names):
                if i < len(per_class_map):
                    class_metrics[class_name] = float(per_class_map[i])
        else:
            class_metrics = {}
        
        print(f"✅ Overall mAP@0.5: {metrics['mAP50']:.4f}")
        print(f"✅ Overall mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
        print(f"✅ Precision: {metrics['precision']:.4f}")
        print(f"✅ Recall: {metrics['recall']:.4f}")
        
        return {
            'overall_metrics': metrics,
            'per_class_metrics': class_metrics,
            'results_object': results
        }
    
    def generate_evaluation_report(self, eval_results):
        """
        Generate comprehensive evaluation report
        """
        print("\n📊 Generating evaluation report...")
        
        # Create report dictionary
        report = {
            'model_info': {
                'model_path': str(self.model_path),
                'model_size_mb': os.path.getsize(self.model_path) / (1024 * 1024),
                'num_classes': self.num_classes,
                'class_names': self.class_names
            },
            'performance_metrics': eval_results['overall_metrics'],
            'per_class_performance': eval_results['per_class_metrics']
        }
        
        # Save report as JSON
        report_path = self.output_dir / 'evaluation_report.json'
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        # Create performance summary table
        summary_df = pd.DataFrame([
            ['mAP@0.5', f"{report['performance_metrics']['mAP50']:.4f}"],
            ['mAP@0.5:0.95', f"{report['performance_metrics']['mAP50-95']:.4f}"],
            ['Precision', f"{report['performance_metrics']['precision']:.4f}"],
            ['Recall', f"{report['performance_metrics']['recall']:.4f}"],
            ['Model Size', f"{report['model_info']['model_size_mb']:.2f} MB"],
            ['Classes', f"{report['model_info']['num_classes']}"]
        ], columns=['Metric', 'Value'])
        
        # Save summary table
        summary_path = self.output_dir / 'performance_summary.csv'
        summary_df.to_csv(summary_path, index=False)
        
        print(f"✅ Evaluation report saved to: {report_path}")
        print(f"✅ Performance summary saved to: {summary_path}")
        
        return report
    
    def create_visualizations(self, eval_results):
        """
        Create visualization plots
        """
        print("\n📈 Creating visualization plots...")
        
        # Set style
        plt.style.use('default')
        sns.set_palette("husl")
        
        # 1. Per-class performance bar chart
        if eval_results['per_class_metrics']:
            fig, ax = plt.subplots(figsize=(12, 8))
            
            classes = list(eval_results['per_class_metrics'].keys())
            scores = list(eval_results['per_class_metrics'].values())
            
            bars = ax.bar(classes, scores, color='skyblue', alpha=0.7)
            ax.set_title('Per-Class mAP@0.5 Performance', fontsize=16, fontweight='bold')
            ax.set_xlabel('Hand Sign Classes', fontsize=12)
            ax.set_ylabel('mAP@0.5', fontsize=12)
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar, score in zip(bars, scores):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{score:.3f}', ha='center', va='bottom', fontsize=8)
            
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            plt.savefig(self.output_dir / 'per_class_performance.png', dpi=300, bbox_inches='tight')
            plt.close()
        
        # 2. Overall metrics radar chart
        metrics = eval_results['overall_metrics']
        
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        categories = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
        values = [metrics['mAP50'], metrics['mAP50-95'], metrics['precision'], metrics['recall']]
        
        # Close the radar chart
        values += values[:1]
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label='Model Performance')
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Overall Model Performance Radar Chart', 
                    fontsize=14, fontweight='bold', pad=20)
        ax.grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'performance_radar.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Visualizations saved to: {self.output_dir}")
    
    def run_full_evaluation(self):
        """
        Run complete evaluation pipeline
        """
        print("🚀 Starting full model evaluation...")
        
        # Evaluate on test set
        eval_results = self.evaluate_on_test_set()
        if eval_results is None:
            print("❌ Evaluation failed!")
            return None
        
        # Generate report
        report = self.generate_evaluation_report(eval_results)
        
        # Create visualizations
        self.create_visualizations(eval_results)
        
        print(f"\n✅ Evaluation completed successfully!")
        print(f"📁 Results saved to: {self.output_dir}")
        
        return report

def main():
    """
    Main evaluation function
    """
    # Configuration
    model_path = "runs/last/weights/best.pt"
    data_config_path = "data/datasets/data.yaml"
    
    # Check if model exists
    if not os.path.exists(model_path):
        print(f"❌ Model not found at: {model_path}")
        print("Please train the model first or check the path.")
        return
    
    # Check if data config exists
    if not os.path.exists(data_config_path):
        print(f"❌ Data config not found at: {data_config_path}")
        print("Please check the data configuration path.")
        return
    
    # Run evaluation
    evaluator = ModelEvaluator(model_path, data_config_path)
    report = evaluator.run_full_evaluation()
    
    if report:
        print("\n📋 Evaluation Summary:")
        print(f"  • mAP@0.5: {report['performance_metrics']['mAP50']:.4f}")
        print(f"  • mAP@0.5:0.95: {report['performance_metrics']['mAP50-95']:.4f}")
        print(f"  • Precision: {report['performance_metrics']['precision']:.4f}")
        print(f"  • Recall: {report['performance_metrics']['recall']:.4f}")
        print(f"  • Model Size: {report['model_info']['model_size_mb']:.2f} MB")

if __name__ == "__main__":
    main()
