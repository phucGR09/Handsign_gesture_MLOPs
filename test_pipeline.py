#!/usr/bin/env python3
"""
Pipeline Test Script
Tests individual pipeline components before running complete pipeline
"""

import sys
import traceback
from pathlib import Path

def test_imports():
    """Test all pipeline component imports"""
    print("🔍 Testing Pipeline Component Imports")
    print("=" * 50)
    
    tests = [
        ("Config Loader", "from config.config_loader import get_config"),
        ("Data Ingestion", "from pipeline.data_pipeline.ingestion import data_ingestion_flow"),
        ("Data Validation", "from pipeline.data_pipeline.validation import data_validation_flow"),
        ("Data Augmentation", "from pipeline.data_pipeline.augmentation import data_augmentation_flow"),
        ("Model Training", "from pipeline.model_pipeline.training import auto_training_flow"),
        ("Model Evaluation", "from pipeline.model_pipeline.evaluation import model_evaluation_flow"),
        ("CI/CD Deploy", "from pipeline.ci_cd.deploy import deployment_flow"),
        ("Monitoring", "from pipeline.monitoring.pipeline_monitor import pipeline_monitoring_flow"),
        ("Master Orchestrator", "from pipeline.master_orchestrator import mlops_master_pipeline"),
    ]
    
    results = []
    for name, import_stmt in tests:
        try:
            print(f"Testing {name}...", end=" ")
            exec(import_stmt)
            print("✅ OK")
            results.append((name, True))
        except Exception as e:
            print(f"❌ FAIL: {str(e)}")
            results.append((name, False))
    
    return results

def test_config():
    """Test configuration loading"""
    print("\n🔧 Testing Configuration")
    print("=" * 50)
    
    try:
        from config.config_loader import get_config
        config = get_config()
        
        print("✅ Config loaded successfully")
        
        # Test specific config sections
        data_config = config.get_data_config()
        model_config = config.get_model_config()
        mlflow_config = config.get_mlflow_config()
        
        print(f"✅ Data classes: {len(data_config.classes)}")
        print(f"✅ Model: {model_config.model_name}")
        print(f"✅ MLflow URI: {mlflow_config.tracking_uri}")
        
        return True
        
    except Exception as e:
        print(f"❌ Config test failed: {e}")
        traceback.print_exc()
        return False

def test_directories():
    """Test required directories exist"""
    print("\n📁 Testing Directory Structure")
    print("=" * 50)
    
    required_dirs = [
        "data/raw",
        "data/processed", 
        "data/incoming",
        "data/archive",
        "ml/models",
        "pipeline/data_pipeline",
        "pipeline/model_pipeline",
        "pipeline/ci_cd",
        "pipeline/monitoring",
        "config",
        "logs"
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"✅ {dir_path}")
        else:
            print(f"❌ Missing: {dir_path}")
            all_exist = False
    
    return all_exist

def run_simple_pipeline():
    """Run a simple pipeline test"""
    print("\n🚀 Testing Simple Pipeline Execution")
    print("=" * 50)
    
    try:
        from pipeline.monitoring.pipeline_monitor import log_pipeline_metrics
        
        # Test metrics logging
        log_pipeline_metrics("test_pipeline", "started")
        print("✅ Pipeline metrics logged")
        
        log_pipeline_metrics("test_pipeline", "completed", duration=5.0)
        print("✅ Pipeline completion logged")
        
        return True
        
    except Exception as e:
        print(f"❌ Simple pipeline test failed: {e}")
        traceback.print_exc()
        return False

def main():
    """Run all pipeline tests"""
    print("🧪 MLOps Pipeline Test Suite")
    print("=" * 70)
    
    # Test imports
    import_results = test_imports()
    
    # Test configuration
    config_success = test_config()
    
    # Test directories
    dir_success = test_directories()
    
    # Test simple pipeline
    pipeline_success = run_simple_pipeline()
    
    # Summary
    print("\n📊 Test Summary")
    print("=" * 50)
    
    import_passed = sum(1 for _, success in import_results if success)
    import_total = len(import_results)
    
    print(f"Import Tests: {import_passed}/{import_total}")
    print(f"Config Test: {'✅' if config_success else '❌'}")
    print(f"Directory Test: {'✅' if dir_success else '❌'}")
    print(f"Pipeline Test: {'✅' if pipeline_success else '❌'}")
    
    overall_success = (
        import_passed == import_total and 
        config_success and 
        dir_success and 
        pipeline_success
    )
    
    if overall_success:
        print("\n🎉 All tests passed! Pipeline is ready for execution.")
        return True
    else:
        print("\n⚠️ Some tests failed. Check errors above.")
        
        print("\nFailed import tests:")
        for name, success in import_results:
            if not success:
                print(f"  ❌ {name}")
        
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
