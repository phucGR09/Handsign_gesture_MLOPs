#!/usr/bin/env python3
"""
Test Monitoring Flow Only
"""

if __name__ == "__main__":
    try:
        print("🔍 Testing monitoring flow...")
        
        import sys
        from pathlib import Path
        sys.path.append(str(Path(__file__).parent))
        
        from pipeline.monitoring.pipeline_monitor import pipeline_monitoring_flow
        
        result = pipeline_monitoring_flow()
        print(f"✅ Monitoring result: {result}")
        print(f"📊 Result type: {type(result)}")
        
        if result:
            print(f"📈 Status: {result.get('status', 'unknown')}")
            print(f"🚨 Alerts: {result.get('alerts_count', 0)}")
        else:
            print("⚠️ Monitoring returned None")
            
    except Exception as e:
        print(f"❌ Monitoring test failed: {e}")
        import traceback
        traceback.print_exc()
