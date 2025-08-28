#!/usr/bin/env python3
"""
Simple Pipeline Test with Fixed Strategy
"""

if __name__ == "__main__":
    try:
        print("🚀 Testing with fixed strategy...")
        
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent))
        
        from prefect import flow
        
        @flow(name="Simple Test Flow")
        def simple_test_flow():
            """Simple test without complex dependencies"""
            
            # Fixed strategy for testing
            strategy = {
                "run_data_pipeline": False,
                "run_training": False,
                "run_evaluation": False,
                "run_deployment": False,
                "reason": "Simple test - monitoring only"
            }
            
            results = {
                "master_pipeline_status": "completed",
                "strategy": strategy,
                "test": "success"
            }
            
            return results
        
        result = simple_test_flow()
        print(f"✅ Simple test result: {result}")
        
    except Exception as e:
        print(f"❌ Simple test failed: {e}")
        import traceback
        traceback.print_exc()
