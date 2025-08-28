#!/usr/bin/env python3
"""
Simple Pipeline Debug Test
"""

def test_strategy_function():
    """Test strategy function directly"""
    print("🔍 Testing strategy function...")
    
    try:
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent))
        
        from pipeline.master_orchestrator import determine_pipeline_strategy
        
        # Test different scenarios
        result1 = determine_pipeline_strategy(False, False, True)
        print(f"✅ Scheduled trigger result: {result1}")
        
        result2 = determine_pipeline_strategy(False, False, False)
        print(f"✅ No trigger result: {result2}")
        
        return True
        
    except Exception as e:
        print(f"❌ Strategy test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_strategy_function()
