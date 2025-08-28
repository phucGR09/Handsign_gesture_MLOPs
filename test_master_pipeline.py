#!/usr/bin/env python3
"""
Quick MLOps Pipeline Test
"""

if __name__ == "__main__":
    try:
        print("🚀 Testing MLOps Pipeline...")
        
        # Test import
        from pipeline.master_orchestrator import mlops_master_pipeline
        print("✅ Import successful")
        
        # Test pipeline execution
        result = mlops_master_pipeline(trigger_type="manual")
        
        if result and result.get("master_pipeline_status") == "completed":
            print("🎉 Pipeline completed successfully!")
            print(f"📊 Results: {result.get('success_summary', {})}")
        else:
            print(f"⚠️ Pipeline status: {result.get('master_pipeline_status', 'unknown')}")
            if result.get('error'):
                print(f"❌ Error: {result['error']}")
                
    except Exception as e:
        print(f"❌ Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()
