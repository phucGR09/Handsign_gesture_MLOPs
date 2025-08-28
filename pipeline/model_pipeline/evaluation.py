# pipeline/model_pipeline/evaluation.py
"""
Model Evaluation Pipeline for Hand Sign Recognition
Comprehensive model evaluation and metrics generation
"""

from prefect import flow, task
from ultralytics import YOLO
import yaml
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from datetime import datetime
import logging
import mlflow

logger = logging.getLogger(__name__)

@task
def load_model_for_evaluation(model_path):
    """Load trained model for evaluation"""
    try:
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}")
        
        model = YOLO(model_path)
        logger.info(f"Loaded model from {model_path}")
        
        # Get model info
        model_info = {
            "model_path": str(model_path),
            "model_size_mb": Path(model_path).stat().st_size / (1024 * 1024),
            "model_type": str(model.model.__class__.__name__),
            "total_params": sum(p.numel() for p in model.model.parameters()),
        }
        
        return model, model_info
        
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise

@task
def run_model_validation(model, data_config_path, split='test'):
    """Run model validation on specified dataset split"""
    try:
        logger.info(f"Running validation on {split} split")
        
        # Run validation
        results = model.val(
            data=data_config_path,
            split=split,
            save_json=True,
            save_hybrid=True,
            plots=True,
            verbose=True,
            conf=0.25,  # Confidence threshold
            iou=0.5     # IoU threshold
        )
        
        # Extract comprehensive metrics
        box_metrics = results.box
        
        metrics = {
            # Overall metrics
            "mAP50": float(box_metrics.map50) if box_metrics.map50 is not None else 0.0,
            "mAP50-95": float(box_metrics.map) if box_metrics.map is not None else 0.0,
            "precision": float(box_metrics.mp) if box_metrics.mp is not None else 0.0,
            "recall": float(box_metrics.mr) if box_metrics.mr is not None else 0.0,
            "fitness": float(results.fitness) if hasattr(results, 'fitness') else 0.0,
            
            # Per-class metrics
            "per_class_precision": box_metrics.p.tolist() if box_metrics.p is not None else [],
            "per_class_recall": box_metrics.r.tolist() if box_metrics.r is not None else [],
            "per_class_mAP50": box_metrics.ap50.tolist() if box_metrics.ap50 is not None else [],
            "per_class_mAP": box_metrics.ap.tolist() if box_metrics.ap is not None else [],
            
            # Additional metrics
            "total_images": int(results.seen) if hasattr(results, 'seen') else 0,
            "total_labels": int(results.nt) if hasattr(results, 'nt') else 0,
        }
        
        logger.info(f"Validation completed - mAP50: {metrics['mAP50']:.4f}, mAP50-95: {metrics['mAP50-95']:.4f}")
        
        return metrics, results
        
    except Exception as e:
        logger.error(f"Validation failed: {e}")
        raise

@task
def analyze_class_performance(metrics, class_names):
    """Analyze per-class performance"""
    analysis = {
        "class_performance": [],
        "best_classes": [],
        "worst_classes": [],
        "class_statistics": {}
    }
    
    if metrics["per_class_mAP50"] and class_names:
        # Create per-class performance data
        class_data = []
        for i, (precision, recall, map50, map_avg) in enumerate(zip(
            metrics["per_class_precision"],
            metrics["per_class_recall"], 
            metrics["per_class_mAP50"],
            metrics["per_class_mAP"]
        )):
            if i < len(class_names):
                class_info = {
                    "class_id": i,
                    "class_name": class_names[i],
                    "precision": float(precision),
                    "recall": float(recall),
                    "mAP50": float(map50),
                    "mAP50-95": float(map_avg),
                    "f1_score": 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                }
                class_data.append(class_info)
        
        analysis["class_performance"] = class_data
        
        # Find best and worst performing classes
        if class_data:
            sorted_by_map50 = sorted(class_data, key=lambda x: x["mAP50"], reverse=True)
            analysis["best_classes"] = sorted_by_map50[:5]  # Top 5
            analysis["worst_classes"] = sorted_by_map50[-5:]  # Bottom 5
            
            # Calculate statistics
            map50_values = [c["mAP50"] for c in class_data]
            analysis["class_statistics"] = {
                "mean_mAP50": np.mean(map50_values),
                "std_mAP50": np.std(map50_values),
                "min_mAP50": np.min(map50_values),
                "max_mAP50": np.max(map50_values),
                "classes_above_threshold": sum(1 for x in map50_values if x > 0.5)
            }
    
    return analysis

@task
def compare_with_baseline(current_metrics, baseline_path="models/baseline_metrics.json"):
    """Compare current model with baseline performance"""
    comparison = {
        "baseline_exists": False,
        "improvement": {},
        "regression": {},
        "overall_better": False
    }
    
    try:
        if Path(baseline_path).exists():
            with open(baseline_path, 'r') as f:
                baseline_metrics = json.load(f)
            
            comparison["baseline_exists"] = True
            
            # Compare key metrics
            key_metrics = ["mAP50", "mAP50-95", "precision", "recall"]
            
            for metric in key_metrics:
                if metric in baseline_metrics and metric in current_metrics:
                    baseline_val = baseline_metrics[metric]
                    current_val = current_metrics[metric]
                    improvement = current_val - baseline_val
                    
                    if improvement > 0:
                        comparison["improvement"][metric] = {
                            "baseline": baseline_val,
                            "current": current_val,
                            "improvement": improvement,
                            "improvement_pct": (improvement / baseline_val * 100) if baseline_val > 0 else 0
                        }
                    elif improvement < 0:
                        comparison["regression"][metric] = {
                            "baseline": baseline_val,
                            "current": current_val,
                            "regression": abs(improvement),
                            "regression_pct": (abs(improvement) / baseline_val * 100) if baseline_val > 0 else 0
                        }
            
            # Overall assessment
            map50_improved = current_metrics.get("mAP50", 0) > baseline_metrics.get("mAP50", 0)
            map_improved = current_metrics.get("mAP50-95", 0) > baseline_metrics.get("mAP50-95", 0)
            comparison["overall_better"] = map50_improved and map_improved
            
            logger.info(f"Baseline comparison: Overall better = {comparison['overall_better']}")
        
        else:
            logger.info("No baseline found - current model will become baseline")
            
    except Exception as e:
        logger.warning(f"Baseline comparison failed: {e}")
    
    return comparison

@task
def generate_evaluation_visualizations(metrics, class_analysis, output_dir="evaluation_results"):
    """Generate evaluation visualization plots"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Set style
    plt.style.use('default')
    sns.set_palette("husl")
    
    visualizations = []
    
    try:
        # 1. Overall metrics radar chart
        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))
        
        categories = ['mAP@0.5', 'mAP@0.5:0.95', 'Precision', 'Recall']
        values = [
            metrics['mAP50'], 
            metrics['mAP50-95'], 
            metrics['precision'], 
            metrics['recall']
        ]
        
        # Close the radar chart
        values += values[:1]
        angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
        angles += angles[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, label='Model Performance')
        ax.fill(angles, values, alpha=0.25)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 1)
        ax.set_title('Overall Model Performance', fontsize=14, fontweight='bold', pad=20)
        ax.grid(True)
        
        radar_path = output_path / 'performance_radar.png'
        plt.savefig(radar_path, dpi=300, bbox_inches='tight')
        plt.close()
        visualizations.append(str(radar_path))
        
        # 2. Per-class performance bar chart
        if class_analysis["class_performance"]:
            fig, ax = plt.subplots(figsize=(15, 8))
            
            class_data = class_analysis["class_performance"]
            class_names = [c["class_name"] for c in class_data]
            map50_scores = [c["mAP50"] for c in class_data]
            
            bars = ax.bar(class_names, map50_scores, color='skyblue', alpha=0.7)
            ax.set_title('Per-Class mAP@0.5 Performance', fontsize=16, fontweight='bold')
            ax.set_xlabel('Hand Sign Classes', fontsize=12)
            ax.set_ylabel('mAP@0.5', fontsize=12)
            ax.set_ylim(0, 1)
            
            # Add value labels on bars
            for bar, score in zip(bars, map50_scores):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{score:.3f}', ha='center', va='bottom', fontsize=8)
            
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            
            class_bar_path = output_path / 'per_class_performance.png'
            plt.savefig(class_bar_path, dpi=300, bbox_inches='tight')
            plt.close()
            visualizations.append(str(class_bar_path))
        
        # 3. Precision-Recall scatter plot
        if class_analysis["class_performance"]:
            fig, ax = plt.subplots(figsize=(10, 8))
            
            precisions = [c["precision"] for c in class_analysis["class_performance"]]
            recalls = [c["recall"] for c in class_analysis["class_performance"]]
            class_names = [c["class_name"] for c in class_analysis["class_performance"]]
            
            scatter = ax.scatter(recalls, precisions, alpha=0.6, s=60)
            
            # Add class labels
            for i, txt in enumerate(class_names):
                ax.annotate(txt, (recalls[i], precisions[i]), xytext=(5, 5), 
                           textcoords='offset points', fontsize=8)
            
            ax.set_xlabel('Recall', fontsize=12)
            ax.set_ylabel('Precision', fontsize=12)
            ax.set_title('Precision vs Recall by Class', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            
            pr_scatter_path = output_path / 'precision_recall_scatter.png'
            plt.savefig(pr_scatter_path, dpi=300, bbox_inches='tight')
            plt.close()
            visualizations.append(str(pr_scatter_path))
        
        logger.info(f"Generated {len(visualizations)} visualization plots")
        
    except Exception as e:
        logger.error(f"Visualization generation failed: {e}")
    
    return visualizations

@task
def save_evaluation_report(model_info, metrics, class_analysis, baseline_comparison, 
                          visualizations, output_dir="evaluation_results"):
    """Save comprehensive evaluation report"""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Compile comprehensive report
    report = {
        "evaluation_timestamp": datetime.now().isoformat(),
        "model_info": model_info,
        "overall_metrics": metrics,
        "class_analysis": class_analysis,
        "baseline_comparison": baseline_comparison,
        "visualizations": visualizations,
        "evaluation_summary": {
            "total_classes": len(class_analysis.get("class_performance", [])),
            "best_performing_class": class_analysis.get("best_classes", [{}])[0].get("class_name", "N/A"),
            "worst_performing_class": class_analysis.get("worst_classes", [{}])[0].get("class_name", "N/A"),
            "classes_above_50_map": class_analysis.get("class_statistics", {}).get("classes_above_threshold", 0),
            "overall_grade": "A" if metrics.get("mAP50", 0) > 0.8 else "B" if metrics.get("mAP50", 0) > 0.6 else "C"
        }
    }
    
    # Save detailed JSON report
    report_path = output_path / 'evaluation_report.json'
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    # Save metrics CSV for easy analysis
    if class_analysis.get("class_performance"):
        df = pd.DataFrame(class_analysis["class_performance"])
        csv_path = output_path / 'class_performance.csv'
        df.to_csv(csv_path, index=False)
    
    # Generate human-readable summary
    summary_text = generate_evaluation_summary(report)
    summary_path = output_path / 'evaluation_summary.txt'
    with open(summary_path, 'w') as f:
        f.write(summary_text)
    
    logger.info(f"Evaluation report saved to {report_path}")
    
    return report

@task
def generate_evaluation_summary(report):
    """Generate human-readable evaluation summary"""
    metrics = report["overall_metrics"]
    class_stats = report["class_analysis"].get("class_statistics", {})
    
    summary = f"""
HAND SIGN RECOGNITION MODEL EVALUATION REPORT
=============================================
Generated: {report['evaluation_timestamp']}
Model: {report['model_info']['model_path']}

OVERALL PERFORMANCE
-------------------
mAP@0.5:      {metrics['mAP50']:.4f}
mAP@0.5:0.95: {metrics['mAP50-95']:.4f}
Precision:    {metrics['precision']:.4f}
Recall:       {metrics['recall']:.4f}
F1-Score:     {2 * metrics['precision'] * metrics['recall'] / (metrics['precision'] + metrics['recall']):.4f}

MODEL INFO
----------
Size:         {report['model_info']['model_size_mb']:.2f} MB
Parameters:   {report['model_info']['total_params']:,}
Images:       {metrics['total_images']}
Labels:       {metrics['total_labels']}

CLASS PERFORMANCE
-----------------
Total Classes:           {report['evaluation_summary']['total_classes']}
Classes above 50% mAP:   {class_stats.get('classes_above_threshold', 0)}
Best Class:             {report['evaluation_summary']['best_performing_class']}
Worst Class:            {report['evaluation_summary']['worst_performing_class']}
Average mAP@0.5:        {class_stats.get('mean_mAP50', 0):.4f}

OVERALL GRADE: {report['evaluation_summary']['overall_grade']}
"""
    
    if report["baseline_comparison"]["baseline_exists"]:
        summary += "\nBASELINE COMPARISON\n-------------------\n"
        if report["baseline_comparison"]["overall_better"]:
            summary += "✅ Model performance IMPROVED over baseline\n"
        else:
            summary += "⚠️  Model performance DECLINED from baseline\n"
        
        for metric, data in report["baseline_comparison"]["improvement"].items():
            summary += f"📈 {metric}: +{data['improvement_pct']:.2f}% improvement\n"
        
        for metric, data in report["baseline_comparison"]["regression"].items():
            summary += f"📉 {metric}: -{data['regression_pct']:.2f}% regression\n"
    
    return summary

@task
def update_baseline_if_better(metrics, baseline_comparison, baseline_path="models/baseline_metrics.json"):
    """Update baseline metrics if current model is better"""
    try:
        should_update = False
        
        if not baseline_comparison["baseline_exists"]:
            should_update = True
            reason = "No existing baseline"
        elif baseline_comparison["overall_better"]:
            should_update = True
            reason = "Model performance improved"
        else:
            reason = "Model performance not better than baseline"
        
        if should_update:
            # Ensure directory exists
            Path(baseline_path).parent.mkdir(parents=True, exist_ok=True)
            
            # Save new baseline
            baseline_metrics = {
                "mAP50": metrics["mAP50"],
                "mAP50-95": metrics["mAP50-95"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "fitness": metrics["fitness"],
                "updated_timestamp": datetime.now().isoformat()
            }
            
            with open(baseline_path, 'w') as f:
                json.dump(baseline_metrics, f, indent=2)
            
            logger.info(f"Baseline updated: {reason}")
            return True, reason
        else:
            logger.info(f"Baseline not updated: {reason}")
            return False, reason
            
    except Exception as e:
        logger.error(f"Failed to update baseline: {e}")
        return False, str(e)

@flow(name="Model Evaluation Pipeline")
def model_evaluation_flow(model_path="runs/last/weights/best.pt", 
                         data_config_path="data/datasets/data.yaml",
                         split="test"):
    """Complete model evaluation workflow"""
    logger.info(f"Starting model evaluation for {model_path}")
    
    try:
        # 1. Load model
        model, model_info = load_model_for_evaluation(model_path)
        
        # 2. Load class names from data config
        with open(data_config_path, 'r') as f:
            data_config = yaml.safe_load(f)
        class_names = data_config.get('names', [])
        
        # 3. Run validation
        metrics, validation_results = run_model_validation(model, data_config_path, split)
        
        # 4. Analyze class performance
        class_analysis = analyze_class_performance(metrics, class_names)
        
        # 5. Compare with baseline
        baseline_comparison = compare_with_baseline(metrics)
        
        # 6. Generate visualizations
        visualizations = generate_evaluation_visualizations(metrics, class_analysis)
        
        # 7. Save comprehensive report
        evaluation_report = save_evaluation_report(
            model_info, metrics, class_analysis, baseline_comparison, visualizations
        )
        
        # 8. Update baseline if better
        baseline_updated, baseline_reason = update_baseline_if_better(metrics, baseline_comparison)
        
        # 9. Log to MLflow if available
        try:
            with mlflow.start_run(run_name=f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
                mlflow.log_params(model_info)
                mlflow.log_metrics(metrics)
                mlflow.log_param("baseline_updated", baseline_updated)
                mlflow.log_param("baseline_reason", baseline_reason)
                
                # Log artifacts
                mlflow.log_artifacts("evaluation_results", "evaluation_artifacts")
        except Exception as e:
            logger.warning(f"MLflow logging failed: {e}")
        
        # 10. Generate final summary
        final_summary = {
            "status": "completed",
            "model_path": model_path,
            "evaluation_metrics": metrics,
            "model_info": model_info,
            "class_performance": class_analysis,
            "baseline_comparison": baseline_comparison,
            "baseline_updated": baseline_updated,
            "evaluation_report_path": "evaluation_results/evaluation_report.json",
            "visualizations": visualizations,
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Evaluation completed successfully - mAP50: {metrics['mAP50']:.4f}")
        
        return final_summary
        
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        return {
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

if __name__ == "__main__":
    # Test evaluation pipeline
    result = model_evaluation_flow()
    if result["status"] == "completed":
        print(f"✅ Evaluation completed - mAP50: {result['evaluation_metrics']['mAP50']:.4f}")
    else:
        print(f"❌ Evaluation failed: {result['error']}")
