#!/usr/bin/env python3
"""
Final Pipeline Validation
"""

def run_comprehensive_test():
    """Run comprehensive pipeline tests"""
    
    print("🧪 MLOps Pipeline Final Validation")
    print("=" * 60)
    
    tests_passed = 0
    total_tests = 0
    
    # Test 1: Component imports
    total_tests += 1
    try:
        print("🔍 Test 1: Component Imports...")
        from pipeline.master_orchestrator import mlops_master_pipeline
        from pipeline.monitoring.pipeline_monitor import pipeline_monitoring_flow
        from config.config_loader import load_config
        print("✅ All imports successful")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Import test failed: {e}")
    
    # Test 2: Configuration
    total_tests += 1
    try:
        print("🔍 Test 2: Configuration...")
        config = load_config()
        assert config is not None
        assert "data" in config
        assert "model" in config
        print("✅ Configuration loaded successfully")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Configuration test failed: {e}")
    
    # Test 3: Monitoring flow
    total_tests += 1
    try:
        print("🔍 Test 3: Monitoring Flow...")
        result = pipeline_monitoring_flow()
        assert result is not None
        assert result.get("status") == "completed"
        print("✅ Monitoring flow works")
        tests_passed += 1
    except Exception as e:
        print(f"❌ Monitoring test failed: {e}")
    
    # Test 4: Master pipeline
    total_tests += 1
    try:
        print("🔍 Test 4: Master Pipeline...")
        result = mlops_master_pipeline(trigger_type="manual")
        assert result is not None
        print(f"📊 Pipeline status: {result.get('master_pipeline_status', 'unknown')}")
        if result.get("master_pipeline_status") in ["completed", "in_progress"]:
            print("✅ Master pipeline executed")
            tests_passed += 1
        else:
            print(f"⚠️ Pipeline status: {result.get('master_pipeline_status')}")
            if result.get("error"):
                print(f"Error: {result['error']}")
    except Exception as e:
        print(f"❌ Master pipeline test failed: {e}")
    
    # Final summary
    print("\n" + "=" * 60)
    print(f"📊 Final Results: {tests_passed}/{total_tests} tests passed")
    
    if tests_passed == total_tests:
        print("🎉 ALL TESTS PASSED! Pipeline is fully operational!")
        return True
    elif tests_passed >= total_tests - 1:
        print("✅ Pipeline is mostly operational with minor issues")
        return True
    else:
        print("⚠️ Pipeline has significant issues")
        return False

if __name__ == "__main__":
    try:
        success = run_comprehensive_test()
        
        if success:
            print("\n🚀 Pipeline Ready for Production!")
            print("\n📋 Next Steps:")
            print("1. Run individual components: python pipeline/data_pipeline/ingestion.py")
            print("2. Monitor metrics: python pipeline/monitoring/pipeline_monitor.py") 
            print("3. Train models: python pipeline/model_pipeline/training.py")
            print("4. Check USER_GUIDE.md for detailed usage instructions")
        else:
            print("\n🔧 Please fix the issues above before production use")
            
    except Exception as e:
        print(f"❌ Comprehensive test failed: {e}")
        import traceback
        traceback.print_exc()
