#!/usr/bin/env python3
"""
🚀 MLOps Pipeline Launcher
Quick start script for Hand Sign Detection MLOps Pipeline
"""

import os
import sys
from pathlib import Path

def main():
    """Main launcher function"""
    
    print("🤖 Hand Sign Detection MLOps Pipeline")
    print("=" * 50)
    
    # Check environment
    if not os.path.exists("env"):
        print("❌ Virtual environment not found!")
        print("Please create virtual environment: python -m venv env")
        return False
    
    # Check if we're in the right directory
    if not os.path.exists("pipeline"):
        print("❌ Pipeline directory not found!")
        print("Please run from handsign-mlops root directory")
        return False
    
    print("📋 Available Options:")
    print("1. 🧪 Test all components")
    print("2. 📊 Create sample data")
    print("3. 🔍 Monitor system")
    print("4. 🚀 Run master pipeline (Prefect)")
    print("5. ⚡ Run simple pipeline (Reliable)")
    print("6. 📖 View documentation")
    print("7. 🏃 Quick demo")
    print("0. Exit")
    
    try:
        choice = input("\n👉 Select option (0-7): ").strip()
        
        if choice == "1":
            print("\n🧪 Running component tests...")
            os.system("python test_pipeline.py")
            
        elif choice == "2":
            print("\n📊 Creating sample data...")
            os.system("python create_sample_data.py")
            
        elif choice == "3":
            print("\n🔍 Running system monitoring...")
            os.system("python pipeline/monitoring/pipeline_monitor.py")
            
        elif choice == "4":
            print("\n🚀 Running master pipeline (Prefect)...")
            os.system("python pipeline/master_orchestrator.py")
            
        elif choice == "5":
            print("\n⚡ Running simple pipeline (Reliable)...")
            os.system("python simple_master_pipeline.py")
            
        elif choice == "6":
            print("\n📖 Opening documentation...")
            if os.path.exists("USER_GUIDE.md"):
                with open("USER_GUIDE.md", "r", encoding="utf-8") as f:
                    content = f.read()
                    print(content[:2000])  # Show first 2000 chars
                    if len(content) > 2000:
                        print("\n... (truncated, see USER_GUIDE.md for full content)")
            else:
                print("Documentation not found")
                
        elif choice == "7":
            print("\n🏃 Running quick demo...")
            print("Step 1: Testing components...")
            os.system("python test_pipeline.py")
            print("\nStep 2: Creating sample data...")
            os.system("python create_sample_data.py")
            print("\nStep 3: Simple pipeline test...")
            os.system("python simple_master_pipeline.py")
            
        elif choice == "0":
            print("👋 Goodbye!")
            return True
            
        else:
            print("❌ Invalid option. Please try again.")
            return main()  # Recursive call for retry
            
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False
    
    # Ask if user wants to continue
    try:
        continue_choice = input("\n🔄 Run another option? (y/n): ").strip().lower()
        if continue_choice in ['y', 'yes']:
            return main()
        else:
            print("👋 Goodbye!")
            return True
    except KeyboardInterrupt:
        print("\n👋 Goodbye!")
        return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
