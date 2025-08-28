#!/usr/bin/env python3
"""
Quick Strategy Test
"""

if __name__ == "__main__":
    try:
        print("🔍 Testing strategy...")
        
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent))
        
        # Test without Prefect flow first
        import importlib
        master_module = importlib.import_module('pipeline.master_orchestrator')
        
        # Call the function directly (not as a task)
        def test_strategy_direct():
            """Test strategy function bypassing Prefect"""
            strategy = {
                "run_data_pipeline": False,
                "run_augmentation": False,
                "run_training": False,
                "run_evaluation": False,
                "run_deployment": False,
                "reason": ""
            }
            
            # Test scheduled trigger
            schedule_triggered = True
            if schedule_triggered:
                strategy.update({
                    "run_evaluation": True,
                    "run_deployment": True,
                    "reason": "Scheduled evaluation and deployment check"
                })
            else:
                strategy["reason"] = "No triggers detected - monitoring only"
            
            return strategy
        
        result = test_strategy_direct()
        print(f"✅ Direct test result: {result}")
        print(f"📊 Result type: {type(result)}")
        
        # Now test with the actual function
        strategy_func = master_module.determine_pipeline_strategy
        
        # Remove @task decorator temporarily for testing
        if hasattr(strategy_func, '__wrapped__'):
            strategy_func = strategy_func.__wrapped__
        
        result2 = strategy_func(False, False, True)  # scheduled trigger
        print(f"✅ Function test result: {result2}")
        print(f"📊 Function result type: {type(result2)}")
        
    except Exception as e:
        print(f"❌ Strategy test failed: {e}")
        import traceback
        traceback.print_exc()
