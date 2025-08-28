# pipeline/master_orchestrator.py
"""
Master MLOps Pipeline Orchestrator
Coordinates all pipeline components for complete automation
"""

from prefect import flow, task
from prefect.server.schemas.schedules import CronSchedule
from datetime import datetime
import logging
import json

# Import all pipeline components (absolute imports from project root)
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from pipeline.data_pipeline.ingestion import data_ingestion_flow
from pipeline.data_pipeline.validation import data_validation_flow
from pipeline.data_pipeline.augmentation import data_augmentation_flow
from pipeline.model_pipeline.training import auto_training_flow
from pipeline.model_pipeline.evaluation import model_evaluation_flow
from pipeline.ci_cd.deploy import deployment_flow
from pipeline.monitoring.pipeline_monitor import pipeline_monitoring_flow, log_pipeline_metrics

logger = logging.getLogger(__name__)

@task
def check_pipeline_prerequisites():
    """Check prerequisites before running pipelines"""
    prerequisites = {
        "data_directory_exists": False,
        "model_directory_exists": False,
        "docker_available": False,
        "mlflow_available": False
    }
    
    try:
        from pathlib import Path
        
        # Check directories
        prerequisites["data_directory_exists"] = Path("data").exists()
        prerequisites["model_directory_exists"] = Path("ml").exists()
        
        # Check Docker
        try:
            import docker
            client = docker.from_env()
            client.ping()
            prerequisites["docker_available"] = True
        except:
            pass
        
        # Check MLflow
        try:
            import requests
            response = requests.get("http://localhost:5000/health", timeout=5)
            prerequisites["mlflow_available"] = response.status_code == 200
        except:
            pass
        
        all_ready = all(prerequisites.values())
        
        logger.info(f"Prerequisites check: {sum(prerequisites.values())}/4 ready")
        
        return prerequisites, all_ready
        
    except Exception as e:
        logger.error(f"Prerequisites check failed: {e}")
        return prerequisites, False

@task
def determine_pipeline_strategy(new_data_available, model_performance_declined, schedule_triggered):
    """Determine which pipelines to run based on conditions"""
    try:
        strategy = {
            "run_data_pipeline": False,
            "run_augmentation": False,
            "run_training": False,
            "run_evaluation": False,
            "run_deployment": False,
            "reason": ""
        }
        
        if new_data_available:
            strategy.update({
                "run_data_pipeline": True,
                "run_training": True,
                "run_evaluation": True,
                "run_deployment": True,
                "reason": "New data detected - full pipeline execution"
            })
        elif model_performance_declined:
            strategy.update({
                "run_augmentation": True,
                "run_training": True,
                "run_evaluation": True,
                "run_deployment": True,
                "reason": "Model performance declined - retraining with augmentation"
            })
        elif schedule_triggered:
            strategy.update({
                "run_evaluation": True,
                "run_deployment": True,
                "reason": "Scheduled evaluation and deployment check"
            })
        else:
            strategy["reason"] = "No triggers detected - monitoring only"
        
        logger.info(f"Pipeline strategy: {strategy['reason']}")
        
        return strategy
        
    except Exception as e:
        logger.error(f"Error in determine_pipeline_strategy: {e}")
        return {
            "run_data_pipeline": False,
            "run_augmentation": False,
            "run_training": False,
            "run_evaluation": False,
            "run_deployment": False,
            "reason": f"Error: {e}"
        }

@flow(name="Data Processing Pipeline")
def data_processing_pipeline():
    """Complete data processing workflow"""
    logger.info("Starting data processing pipeline")
    
    try:
        start_time = datetime.now()
        
        # 1. Data ingestion
        ingestion_result = data_ingestion_flow()
        
        if ingestion_result["status"] != "success":
            logger.warning(f"Data ingestion issues: {ingestion_result['message']}")
        
        # 2. Data validation
        validation_result = data_validation_flow()
        
        if validation_result["overall_status"] != "PASSED":
            logger.warning("Data validation issues detected")
        
        # 3. Data augmentation (if needed)
        augmentation_result = None
        if ingestion_result.get("organization", {}).get("new_counts", {}).get("train", 0) > 0:
            augmentation_result = data_augmentation_flow(
                splits=['train'],
                multiplier=1,
                augmentation_type="standard"
            )
        
        duration = (datetime.now() - start_time).total_seconds()
        
        # Log metrics
        log_pipeline_metrics("data_processing", "completed", duration)
        
        return {
            "status": "completed",
            "ingestion": ingestion_result,
            "validation": validation_result,
            "augmentation": augmentation_result,
            "duration_seconds": duration,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Data processing pipeline failed: {e}")
        log_pipeline_metrics("data_processing", "failed")
        
        return {
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@flow(name="Model Development Pipeline")
def model_development_pipeline():
    """Complete model development workflow"""
    logger.info("Starting model development pipeline")
    
    try:
        start_time = datetime.now()
        
        # 1. Automated training
        training_result = auto_training_flow()
        
        if training_result.get("training_results", {}).get("status") != "completed":
            raise Exception(f"Training failed: {training_result}")
        
        model_path = training_result["training_results"]["model_path"]
        
        # 2. Model evaluation
        evaluation_result = model_evaluation_flow(model_path=model_path)
        
        if evaluation_result["status"] != "completed":
            raise Exception(f"Evaluation failed: {evaluation_result}")
        
        duration = (datetime.now() - start_time).total_seconds()
        model_accuracy = evaluation_result["evaluation_metrics"]["mAP50"]
        
        # Log metrics
        log_pipeline_metrics("model_development", "completed", duration, model_accuracy)
        
        return {
            "status": "completed",
            "training": training_result,
            "evaluation": evaluation_result,
            "model_path": model_path,
            "duration_seconds": duration,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Model development pipeline failed: {e}")
        log_pipeline_metrics("model_development", "failed")
        
        return {
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@flow(name="Deployment Pipeline")
def deployment_pipeline(model_path, environment="staging"):
    """Complete deployment workflow"""
    logger.info(f"Starting deployment pipeline for {environment}")
    
    try:
        start_time = datetime.now()
        
        # Deploy to specified environment
        deployment_result = deployment_flow(model_path=model_path, environment=environment)
        
        if deployment_result["status"] != "completed":
            raise Exception(f"Deployment failed: {deployment_result}")
        
        duration = (datetime.now() - start_time).total_seconds()
        
        # Log metrics
        log_pipeline_metrics(f"deployment_{environment}", "completed", duration)
        
        return {
            "status": "completed",
            "deployment": deployment_result,
            "environment": environment,
            "duration_seconds": duration,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Deployment pipeline failed: {e}")
        log_pipeline_metrics(f"deployment_{environment}", "failed")
        
        return {
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@flow(name="MLOps Master Pipeline")
def mlops_master_pipeline(trigger_type="scheduled"):
    """Master MLOps pipeline orchestrating all components"""
    logger.info(f"Starting MLOps master pipeline - trigger: {trigger_type}")
    
    master_start_time = datetime.now()
    
    try:
        # 1. Check prerequisites
        logger.info("Step 1: Checking prerequisites...")
        prerequisites, all_ready = check_pipeline_prerequisites()
        logger.info(f"Prerequisites result: {prerequisites}, all_ready: {all_ready}")
        
        if not all_ready:
            logger.warning(f"Prerequisites not met: {prerequisites}")
            # Continue with limited functionality
        
        # 2. Monitor system first
        logger.info("Step 2: Starting monitoring...")
        try:
            monitoring_result = pipeline_monitoring_flow()
            logger.info(f"Monitoring result type: {type(monitoring_result)}")
            logger.info(f"Monitoring result: {monitoring_result}")
            
            # Ensure monitoring_result is not None
            if not monitoring_result:
                monitoring_result = {
                    "status": "failed", 
                    "error": "Monitoring returned None",
                    "timestamp": datetime.now().isoformat()
                }
                logger.warning("Monitoring returned None, using fallback")
        except Exception as e:
            logger.error(f"Monitoring failed: {e}")
            monitoring_result = {
                "status": "failed", 
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
        
        # 3. Determine pipeline strategy
        logger.info("Step 3: Determining strategy...")
        new_data_available = trigger_type == "new_data"
        model_performance_declined = trigger_type == "performance_decline"
        schedule_triggered = trigger_type == "scheduled"
        
        logger.info(f"Trigger flags: new_data={new_data_available}, performance={model_performance_declined}, scheduled={schedule_triggered}")
        
        # Use a simple inline strategy instead of task to avoid Prefect issues
        strategy = {
            "run_data_pipeline": False,
            "run_augmentation": False,
            "run_training": False,
            "run_evaluation": False,
            "run_deployment": False,
            "reason": ""
        }
        
        if new_data_available:
            strategy.update({
                "run_data_pipeline": True,
                "run_training": True,
                "run_evaluation": True,
                "run_deployment": True,
                "reason": "New data detected - full pipeline execution"
            })
        elif model_performance_declined:
            strategy.update({
                "run_augmentation": True,
                "run_training": True,
                "run_evaluation": True,
                "run_deployment": True,
                "reason": "Model performance declined - retraining with augmentation"
            })
        elif schedule_triggered:
            strategy.update({
                "run_evaluation": True,
                "run_deployment": True,
                "reason": "Scheduled evaluation and deployment check"
            })
        else:
            strategy["reason"] = "No triggers detected - monitoring only"
        
        logger.info(f"Pipeline strategy: {strategy['reason']}")
        
        logger.info(f"Strategy completed, result type: {type(strategy)}")
        logger.info(f"Strategy value: {strategy}")
        
        # Debug logging
        logger.info(f"Strategy result: {strategy}")
        if not strategy:
            logger.error("Strategy is None - this should not happen!")
            strategy = {"run_data_pipeline": False, "run_training": False, "run_evaluation": False, "run_deployment": False, "reason": "Default fallback"}
        
        logger.info("Creating results dictionary...")
        results = {
            "master_pipeline_status": "in_progress",
            "trigger_type": trigger_type,
            "strategy": strategy,
            "prerequisites": prerequisites,
            "monitoring": monitoring_result,
            "data_processing": None,
            "model_development": None,
            "staging_deployment": None,
            "production_deployment": None
        }
        
        logger.info("Results dictionary created successfully")
        
        # 4. Execute pipelines based on strategy
        logger.info(f"About to check strategy keys: {list(strategy.keys()) if strategy else 'strategy is None'}")
        logger.info(f"Strategy type: {type(strategy)}")
        
        if strategy and strategy.get("run_data_pipeline", False):
            logger.info("Executing data processing pipeline")
            results["data_processing"] = data_processing_pipeline()
        
        if strategy and strategy.get("run_training", False):
            logger.info("Executing model development pipeline")
            results["model_development"] = model_development_pipeline()
            
            # 5. Deploy to staging if model development succeeded
            if results["model_development"]["status"] == "completed":
                model_path = results["model_development"]["model_path"]
                
                logger.info("Executing staging deployment")
                results["staging_deployment"] = deployment_pipeline(model_path, "staging")
                
                # 6. Deploy to production if staging succeeded and model is better
                if (results["staging_deployment"]["status"] == "completed" and
                    results.get("model_development", {}).get("evaluation", {}).get("baseline_comparison", {}).get("overall_better", False)):
                    
                    logger.info("Executing production deployment")
                    results["production_deployment"] = deployment_pipeline(model_path, "production")
        
        elif strategy and strategy.get("run_evaluation", False):
            # Just evaluation and potential deployment of existing model
            logger.info("Running evaluation on existing model")
            evaluation_result = model_evaluation_flow()
            results["evaluation"] = evaluation_result
            
            if evaluation_result["status"] == "completed":
                model_path = "runs/last/weights/best.pt"  # Use existing model
                results["staging_deployment"] = deployment_pipeline(model_path, "staging")
        
        # 7. Final monitoring
        final_monitoring = pipeline_monitoring_flow()
        
        # 8. Generate master pipeline summary
        total_duration = (datetime.now() - master_start_time).total_seconds()
        
        results.update({
            "master_pipeline_status": "completed",
            "total_duration_seconds": total_duration,
            "final_monitoring": final_monitoring,
            "success_summary": {
                "data_processing_success": results.get("data_processing", {}).get("status") == "completed",
                "model_development_success": results.get("model_development", {}).get("status") == "completed",
                "staging_deployment_success": results.get("staging_deployment", {}).get("status") == "completed",
                "production_deployment_success": results.get("production_deployment", {}).get("status") == "completed"
            },
            "completion_timestamp": datetime.now().isoformat()
        })
        
        # Log master pipeline metrics
        log_pipeline_metrics("mlops_master", "completed", total_duration)
        
        # Save comprehensive results
        save_pipeline_results(results)
        
        logger.info(f"MLOps master pipeline completed in {total_duration:.1f}s")
        
        return results
        
    except Exception as e:
        logger.error(f"MLOps master pipeline failed: {e}")
        log_pipeline_metrics("mlops_master", "failed")
        
        return {
            "master_pipeline_status": "failed",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

@task
def save_pipeline_results(results):
    """Save pipeline execution results"""
    try:
        from pathlib import Path
        
        results_dir = Path("pipeline_results")
        results_dir.mkdir(exist_ok=True)
        
        # Save timestamped results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = results_dir / f"pipeline_results_{timestamp}.json"
        
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        # Save latest results
        latest_file = results_dir / "latest_pipeline_results.json"
        with open(latest_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info(f"Pipeline results saved: {results_file}")
        
    except Exception as e:
        logger.error(f"Failed to save pipeline results: {e}")

# Deployment configurations for different schedules
def create_deployments():
    """Create Prefect deployments info (modern Prefect 3.x approach)"""
    
    # Since Deployment.build_from_flow is deprecated, return deployment info
    # Users should use `prefect deploy` or flow.serve() methods instead
    
    deployment_configs = {
        "daily_monitoring": {
            "name": "MLOps-Daily-Monitoring",
            "parameters": {"trigger_type": "scheduled"},
            "schedule": "0 2 * * *",  # 2 AM daily
            "description": "Daily monitoring and basic pipeline checks"
        },
        "weekly_full": {
            "name": "MLOps-Weekly-Full-Pipeline", 
            "parameters": {"trigger_type": "scheduled"},
            "schedule": "0 1 * * 0",  # 1 AM Sundays
            "description": "Weekly complete pipeline execution"
        },
        "manual_trigger": {
            "name": "MLOps-Manual-Trigger",
            "parameters": {},
            "description": "Manual pipeline trigger"
        }
    }
    
    print("📋 Deployment configurations ready:")
    for name, config in deployment_configs.items():
        print(f"  • {config['name']}: {config['description']}")
    
    print("\n🚀 To deploy, use: `prefect deploy` or mlops_master_pipeline.serve()")
    
    return deployment_configs

if __name__ == "__main__":
    # Test master pipeline
    result = mlops_master_pipeline(trigger_type="manual")
    
    if result["master_pipeline_status"] == "completed":
        print("✅ MLOps Master Pipeline completed successfully!")
        print(f"📊 Total duration: {result['total_duration_seconds']:.1f}s")
        
        success_summary = result["success_summary"]
        for step, success in success_summary.items():
            status = "✅" if success else "❌"
            print(f"{status} {step.replace('_', ' ').title()}: {'Success' if success else 'Failed/Skipped'}")
    else:
        print(f"❌ MLOps Master Pipeline failed: {result['error']}")
    
    # Uncomment to show deployment configurations
    # deployment_configs = create_deployments()
    # print(f"Available deployments: {list(deployment_configs.keys())}")
