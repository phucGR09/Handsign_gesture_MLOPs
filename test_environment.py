#!/usr/bin/env python3
"""
Quick MLOps Environment Test Script
Tests all major components to verify setup completion
"""

import sys
import traceback
from datetime import datetime

def test_component(name, import_statement, test_function=None):
    """Test a component import and optional functionality"""
    try:
        print(f"Testing {name}...", end=" ")
        
        # Execute import
        exec(import_statement)
        
        # Run optional test function
        if test_function:
            test_function()
        
        print("✅ OK")
        return True
        
    except Exception as e:
        print(f"❌ FAIL: {str(e)}")
        return False

def test_mlflow():
    """Test MLflow functionality"""
    import mlflow
    print(f"(v{mlflow.__version__})", end=" ")

def test_torch():
    """Test PyTorch functionality"""
    import torch
    print(f"(v{torch.__version__}, CUDA: {torch.cuda.is_available()})", end=" ")

def test_ultralytics():
    """Test Ultralytics functionality"""
    import ultralytics
    from ultralytics import YOLO
    print(f"(v{ultralytics.__version__})", end=" ")

def test_dvc():
    """Test DVC functionality"""
    import dvc
    print(f"(v{dvc.__version__})", end=" ")

def test_prefect():
    """Test Prefect functionality"""
    import prefect
    print(f"(v{prefect.__version__})", end=" ")

def main():
    """Run all component tests"""
    print("🔍 MLOps Environment Test")
    print("=" * 50)
    print(f"Test Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Python: {sys.version}")
    print("=" * 50)
    
    tests = [
        ("Python Core", "import sys, os, pathlib", None),
        ("NumPy", "import numpy as np", lambda: print(f"(v{np.__version__})", end=" ")),
        ("Pandas", "import pandas as pd", lambda: print(f"(v{pd.__version__})", end=" ")),
        ("OpenCV", "import cv2", lambda: print(f"(v{cv2.__version__})", end=" ")),
        ("PyTorch", "import torch", test_torch),
        ("Ultralytics", "import ultralytics", test_ultralytics),
        ("MLflow", "import mlflow", test_mlflow),
        ("DVC", "import dvc", test_dvc),
        ("Prefect", "import prefect", test_prefect),
        ("Prometheus Client", "import prometheus_client", None),
        ("Flask", "import flask", lambda: print(f"(v{flask.__version__})", end=" ")),
        ("Requests", "import requests", lambda: print(f"(v{requests.__version__})", end=" ")),
        ("PyYAML", "import yaml", None),
        ("Albumentations", "import albumentations", lambda: print(f"(v{albumentations.__version__})", end=" ")),
        ("Matplotlib", "import matplotlib", lambda: print(f"(v{matplotlib.__version__})", end=" ")),
        ("Seaborn", "import seaborn", lambda: print(f"(v{seaborn.__version__})", end=" ")),
    ]
    
    results = []
    
    for name, import_stmt, test_func in tests:
        success = test_component(name, import_stmt, test_func)
        results.append((name, success))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 Test Summary")
    print("=" * 50)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    print(f"Passed: {passed}/{total} ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed! Environment is ready.")
        return True
    else:
        print("⚠️  Some tests failed. Check components above.")
        
        print("\nFailed components:")
        for name, success in results:
            if not success:
                print(f"  ❌ {name}")
        
        return False

if __name__ == "__main__":
    try:
        success = main()
        sys.exit(0 if success else 1)
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Test interrupted by user")
        sys.exit(1)
        
    except Exception as e:
        print(f"\n\n💥 Test script error: {e}")
        traceback.print_exc()
        sys.exit(1)
