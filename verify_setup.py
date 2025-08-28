#!/usr/bin/env python3
"""
Final Setup Verification Script
"""

import sys
import subprocess
from pathlib import Path

def main():
    print("🔍 Final MLOps Setup Verification")
    print("=" * 50)
    
    # Check virtual environment
    venv_python = Path("env/Scripts/python.exe")
    if not venv_python.exists():
        print("❌ Virtual environment not found!")
        return False
    
    print(f"✅ Virtual environment: {venv_python.absolute()}")
    
    # Test imports
    test_script = '''
import sys
print("Python:", sys.version.split()[0])
print("Virtual env:", sys.prefix != sys.base_prefix)

# Test core packages
import numpy, pandas, torch, ultralytics
print("✅ Core ML packages OK")

# Test MLOps packages  
import mlflow, dvc, prefect, prometheus_client
print("✅ MLOps packages OK")

# Test versions
print("Package versions:")
print(f"  - PyTorch: {torch.__version__}")
print(f"  - Ultralytics: {ultralytics.__version__}")
print(f"  - MLflow: {mlflow.__version__}")
print(f"  - DVC: {dvc.__version__}")
print(f"  - Prefect: {prefect.__version__}")
print(f"  - NumPy: {numpy.__version__}")
'''
    
    try:
        result = subprocess.run(
            [str(venv_python), "-c", test_script],
            capture_output=True,
            text=True,
            check=True
        )
        
        print("📦 Package Test Results:")
        print(result.stdout)
        
        if result.returncode == 0:
            print("🎉 All packages working correctly!")
            return True
        else:
            print("❌ Package test failed!")
            return False
            
    except subprocess.CalledProcessError as e:
        print(f"❌ Import test failed: {e}")
        print("Error output:", e.stderr)
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
