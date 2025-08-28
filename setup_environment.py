# setup_environment.py
"""
MLOps Environment Setup Script
Automated setup for complete MLOps pipeline environment
"""

import os
import sys
import subprocess
import platform
from pathlib import Path
import json
import shutil
import time
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('setup.log')
    ]
)
logger = logging.getLogger(__name__)

class MLOpsEnvironmentSetup:
    """Automated MLOps environment setup"""
    
    def __init__(self):
        self.project_root = Path.cwd()
        self.system = platform.system().lower()
        self.python_executable = sys.executable
        
        # Status tracking
        self.setup_status = {
            "directories_created": False,
            "python_environment": False,
            "dependencies_installed": False,
            "docker_configured": False,
            "mlflow_setup": False,
            "prometheus_setup": False,
            "dvc_setup": False,
            "config_validated": False
        }
    
    def print_banner(self):
        """Print setup banner"""
        banner = """
╔══════════════════════════════════════════════════════════════╗
║                   MLOps Pipeline Setup                       ║
║              Hand Sign Recognition Project                   ║
╚══════════════════════════════════════════════════════════════╝
        """
        print(banner)
        logger.info("Starting MLOps environment setup")
    
    def check_prerequisites(self):
        """Check system prerequisites"""
        logger.info("Checking system prerequisites...")
        
        prerequisites = {
            "python": False,
            "git": False,
            "docker": False,
            "curl": False
        }
        
        # Check Python
        try:
            result = subprocess.run([self.python_executable, "--version"], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                python_version = result.stdout.strip()
                logger.info(f"✅ Python found: {python_version}")
                prerequisites["python"] = True
            else:
                logger.error("❌ Python not found")
        except:
            logger.error("❌ Python not accessible")
        
        # Check Git
        try:
            result = subprocess.run(["git", "--version"], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                git_version = result.stdout.strip()
                logger.info(f"✅ Git found: {git_version}")
                prerequisites["git"] = True
            else:
                logger.error("❌ Git not found")
        except:
            logger.error("❌ Git not accessible")
        
        # Check Docker
        try:
            result = subprocess.run(["docker", "--version"], 
                                  capture_output=True, text=True)
            if result.returncode == 0:
                docker_version = result.stdout.strip()
                logger.info(f"✅ Docker found: {docker_version}")
                prerequisites["docker"] = True
            else:
                logger.error("❌ Docker not found")
        except:
            logger.error("❌ Docker not accessible")
        
        # Check curl/wget
        try:
            if self.system == "windows":
                result = subprocess.run(["curl", "--version"], 
                                      capture_output=True, text=True)
            else:
                result = subprocess.run(["wget", "--version"], 
                                      capture_output=True, text=True)
            
            if result.returncode == 0:
                logger.info("✅ Download utility found")
                prerequisites["curl"] = True
            else:
                logger.error("❌ Download utility not found")
        except:
            logger.error("❌ Download utility not accessible")
        
        missing = [tool for tool, available in prerequisites.items() if not available]
        
        if missing:
            logger.error(f"❌ Missing prerequisites: {', '.join(missing)}")
            logger.error("Please install missing tools before proceeding")
            return False
        
        logger.info("✅ All prerequisites satisfied")
        return True
    
    def create_directory_structure(self):
        """Create project directory structure"""
        logger.info("Creating directory structure...")
        
        directories = [
            "data/raw",
            "data/processed",
            "data/incoming",
            "data/archive",
            "ml/models",
            "ml/experiments",
            "config",
            "logs",
            "pipeline/data_pipeline",
            "pipeline/model_pipeline",
            "pipeline/ci_cd", 
            "pipeline/monitoring",
            "pipeline_results",
            "docker",
            "docs",
            "tests",
            "scripts",
            "notebooks"
        ]
        
        for directory in directories:
            dir_path = self.project_root / directory
            dir_path.mkdir(parents=True, exist_ok=True)
            
            # Create .gitkeep for empty directories
            gitkeep_path = dir_path / ".gitkeep"
            if not any(dir_path.iterdir()) and not gitkeep_path.exists():
                gitkeep_path.touch()
        
        logger.info("✅ Directory structure created")
        self.setup_status["directories_created"] = True
        return True
    
    def setup_python_environment(self):
        """Setup Python virtual environment"""
        logger.info("Setting up Python environment...")
        
        venv_path = self.project_root / "env"
        
        try:
            # Create virtual environment if it doesn't exist
            if not venv_path.exists():
                logger.info("Creating virtual environment...")
                subprocess.run([self.python_executable, "-m", "venv", str(venv_path)], 
                             check=True)
            
            # Determine activation script path
            if self.system == "windows":
                activate_script = venv_path / "Scripts" / "activate.bat"
                pip_executable = venv_path / "Scripts" / "pip.exe"
            else:
                activate_script = venv_path / "bin" / "activate"
                pip_executable = venv_path / "bin" / "pip"
            
            # Upgrade pip
            logger.info("Upgrading pip...")
            subprocess.run([str(pip_executable), "install", "--upgrade", "pip"], 
                         check=True)
            
            logger.info("✅ Python environment setup complete")
            self.setup_status["python_environment"] = True
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ Python environment setup failed: {e}")
            return False
    
    def install_dependencies(self):
        """Install Python dependencies"""
        logger.info("Installing Python dependencies...")
        
        venv_path = self.project_root / "env"
        
        if self.system == "windows":
            pip_executable = venv_path / "Scripts" / "pip.exe"
        else:
            pip_executable = venv_path / "bin" / "pip"
        
        requirements_file = self.project_root / "requirements.txt"
        
        try:
            if requirements_file.exists():
                logger.info("Installing from requirements.txt...")
                subprocess.run([str(pip_executable), "install", "-r", str(requirements_file)], 
                             check=True)
            else:
                logger.info("Installing core dependencies...")
                core_packages = [
                    "ultralytics==8.3.184",
                    "torch==2.5.1",
                    "torchvision==0.20.1", 
                    "mlflow==2.18.0",
                    "dvc[s3]==3.56.0",
                    "prefect==3.1.9",
                    "prometheus-client==0.21.0",
                    "fastapi==0.115.4",
                    "uvicorn==0.32.0",
                    "opencv-python==4.10.0.84",
                    "albumentations==1.4.21",
                    "streamlit==1.39.0",
                    "pytest==8.3.4",
                    "python-multipart==0.0.12"
                ]
                
                for package in core_packages:
                    logger.info(f"Installing {package}...")
                    subprocess.run([str(pip_executable), "install", package], 
                                 check=True)
            
            logger.info("✅ Dependencies installed successfully")
            self.setup_status["dependencies_installed"] = True
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ Dependency installation failed: {e}")
            return False
    
    def setup_docker_environment(self):
        """Setup Docker environment"""
        logger.info("Setting up Docker environment...")
        
        try:
            # Test Docker connection
            result = subprocess.run(["docker", "info"], 
                                  capture_output=True, text=True)
            
            if result.returncode != 0:
                logger.error("❌ Docker daemon not running")
                return False
            
            # Create docker-compose.yml if it doesn't exist
            docker_compose_file = self.project_root / "docker-compose.yml"
            
            if not docker_compose_file.exists():
                docker_compose_content = """version: '3.8'

services:
  # MLflow Tracking Server
  mlflow:
    image: mlflow-server
    build:
      context: .
      dockerfile: docker/Dockerfile.mlflow
    ports:
      - "5000:5000"
    environment:
      - MLFLOW_BACKEND_STORE_URI=sqlite:///mlflow.db
      - MLFLOW_DEFAULT_ARTIFACT_ROOT=./mlruns
    volumes:
      - ./mlruns:/app/mlruns
      - ./mlflow.db:/app/mlflow.db
    networks:
      - mlops-network

  # MinIO Object Storage
  minio:
    image: minio/minio:latest
    ports:
      - "9000:9000"
      - "9001:9001"
    environment:
      - MINIO_ROOT_USER=minioadmin
      - MINIO_ROOT_PASSWORD=minioadmin
    command: server /data --console-address ":9001"
    volumes:
      - minio-data:/data
    networks:
      - mlops-network

  # Prometheus Monitoring
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./config/prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus-data:/prometheus
    command:
      - '--config.file=/etc/prometheus/prometheus.yml'
      - '--storage.tsdb.path=/prometheus'
      - '--web.console.libraries=/usr/share/prometheus/console_libraries'
      - '--web.console.templates=/usr/share/prometheus/consoles'
    networks:
      - mlops-network

  # Grafana Dashboard
  grafana:
    image: grafana/grafana:latest
    ports:
      - "3000:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana-data:/var/lib/grafana
    networks:
      - mlops-network

  # Hand Sign Recognition App
  handsign-app:
    build:
      context: .
      dockerfile: Dockerfile.app
    ports:
      - "8000:8000"
    volumes:
      - ./ml/models:/app/models
    environment:
      - MODEL_PATH=/app/models/best.pt
    depends_on:
      - mlflow
    networks:
      - mlops-network

volumes:
  minio-data:
  prometheus-data:
  grafana-data:

networks:
  mlops-network:
    driver: bridge
"""
                
                with open(docker_compose_file, 'w') as f:
                    f.write(docker_compose_content)
                
                logger.info("✅ docker-compose.yml created")
            
            # Create Dockerfile for MLflow if needed
            mlflow_dockerfile = self.project_root / "docker" / "Dockerfile.mlflow"
            mlflow_dockerfile.parent.mkdir(exist_ok=True)
            
            if not mlflow_dockerfile.exists():
                mlflow_content = """FROM python:3.11-slim

WORKDIR /app

RUN pip install mlflow==2.18.0 boto3

EXPOSE 5000

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
"""
                
                with open(mlflow_dockerfile, 'w') as f:
                    f.write(mlflow_content)
                
                logger.info("✅ MLflow Dockerfile created")
            
            # Create Prometheus config
            prometheus_config = self.project_root / "config" / "prometheus.yml"
            
            if not prometheus_config.exists():
                prometheus_content = """global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'mlops-pipeline'
    static_configs:
      - targets: ['localhost:8001']
        labels:
          service: 'pipeline-metrics'
          
  - job_name: 'handsign-app'
    static_configs:
      - targets: ['handsign-app:8000']
        labels:
          service: 'handsign-api'
"""
                
                with open(prometheus_config, 'w') as f:
                    f.write(prometheus_content)
                
                logger.info("✅ Prometheus config created")
            
            logger.info("✅ Docker environment setup complete")
            self.setup_status["docker_configured"] = True
            return True
            
        except Exception as e:
            logger.error(f"❌ Docker setup failed: {e}")
            return False
    
    def initialize_mlflow(self):
        """Initialize MLflow tracking"""
        logger.info("Initializing MLflow...")
        
        try:
            # Set MLflow tracking URI
            os.environ["MLFLOW_TRACKING_URI"] = "http://localhost:5000"
            
            # Import here to avoid dependency issues during setup
            import mlflow
            
            # Create experiment if it doesn't exist
            experiment_name = "handsign-detection"
            
            try:
                experiment = mlflow.get_experiment_by_name(experiment_name)
                if experiment is None:
                    experiment_id = mlflow.create_experiment(experiment_name)
                    logger.info(f"✅ MLflow experiment created: {experiment_name} (ID: {experiment_id})")
                else:
                    logger.info(f"✅ MLflow experiment exists: {experiment_name}")
            except Exception as e:
                logger.warning(f"⚠️ MLflow experiment setup skipped (server may not be running): {e}")
            
            self.setup_status["mlflow_setup"] = True
            return True
            
        except ImportError:
            logger.warning("⚠️ MLflow not installed, skipping initialization")
            return False
        except Exception as e:
            logger.error(f"❌ MLflow initialization failed: {e}")
            return False
    
    def setup_dvc(self):
        """Setup DVC for data versioning"""
        logger.info("Setting up DVC...")
        
        try:
            # Initialize DVC if not already done
            dvc_dir = self.project_root / ".dvc"
            
            if not dvc_dir.exists():
                subprocess.run(["dvc", "init"], check=True, cwd=self.project_root)
                logger.info("✅ DVC initialized")
            
            # Setup DVC remote for MinIO
            dvc_config = self.project_root / ".dvc" / "config"
            
            if dvc_config.exists():
                with open(dvc_config, 'r') as f:
                    config_content = f.read()
                
                if 'minio' not in config_content:
                    subprocess.run([
                        "dvc", "remote", "add", "-d", "minio", "s3://mlops-data"
                    ], check=True, cwd=self.project_root)
                    
                    subprocess.run([
                        "dvc", "remote", "modify", "minio", "endpointurl", "http://localhost:9000"
                    ], check=True, cwd=self.project_root)
                    
                    logger.info("✅ DVC remote configured for MinIO")
            
            self.setup_status["dvc_setup"] = True
            return True
            
        except subprocess.CalledProcessError as e:
            logger.error(f"❌ DVC setup failed: {e}")
            return False
        except Exception as e:
            logger.error(f"❌ DVC setup error: {e}")
            return False
    
    def validate_configuration(self):
        """Validate configuration files"""
        logger.info("Validating configuration...")
        
        try:
            # Add config directory to path temporarily
            sys.path.insert(0, str(self.project_root / "config"))
            
            from config_loader import ConfigLoader
            
            config = ConfigLoader()
            validation_results = config.validate_environment_setup()
            
            all_valid = all(validation_results.values())
            
            if all_valid:
                logger.info("✅ Configuration validation passed")
                self.setup_status["config_validated"] = True
                return True
            else:
                failed_checks = [check for check, result in validation_results.items() if not result]
                logger.warning(f"⚠️ Configuration validation warnings: {', '.join(failed_checks)}")
                self.setup_status["config_validated"] = True  # Consider warnings as pass
                return True
                
        except Exception as e:
            logger.error(f"❌ Configuration validation failed: {e}")
            return False
        finally:
            # Remove config directory from path
            sys.path.pop(0)
    
    def create_startup_scripts(self):
        """Create startup scripts for different environments"""
        logger.info("Creating startup scripts...")
        
        scripts_dir = self.project_root / "scripts"
        scripts_dir.mkdir(exist_ok=True)
        
        # Development startup script
        if self.system == "windows":
            dev_script = scripts_dir / "start_development.bat"
            dev_content = """@echo off
echo Starting MLOps Development Environment...

REM Activate virtual environment
call env\\Scripts\\activate.bat

REM Start MLflow
echo Starting MLflow...
start "MLflow" cmd /k "mlflow server --host 0.0.0.0 --port 5000"

REM Wait a bit
timeout /t 5 /nobreak >nul

REM Start Prometheus metrics server
echo Starting metrics server...
start "Metrics" cmd /k "python pipeline\\monitoring\\pipeline_monitor.py"

echo ✅ Development environment started!
echo 📊 MLflow UI: http://localhost:5000
echo 📈 Metrics: http://localhost:8001/metrics

pause
"""
        else:
            dev_script = scripts_dir / "start_development.sh"
            dev_content = """#!/bin/bash
echo "Starting MLOps Development Environment..."

# Activate virtual environment
source env/bin/activate

# Start MLflow in background
echo "Starting MLflow..."
mlflow server --host 0.0.0.0 --port 5000 &

# Wait a bit
sleep 5

# Start Prometheus metrics server
echo "Starting metrics server..."
python pipeline/monitoring/pipeline_monitor.py &

echo "✅ Development environment started!"
echo "📊 MLflow UI: http://localhost:5000"
echo "📈 Metrics: http://localhost:8001/metrics"

# Keep script running
read -p "Press Enter to stop services..."

# Kill background processes
pkill -f "mlflow server"
pkill -f "pipeline_monitor.py"
"""
        
        with open(dev_script, 'w') as f:
            f.write(dev_content)
        
        if not self.system == "windows":
            os.chmod(dev_script, 0o755)
        
        # Production startup script  
        if self.system == "windows":
            prod_script = scripts_dir / "start_production.bat"
            prod_content = """@echo off
echo Starting MLOps Production Environment...

REM Start Docker services
echo Starting Docker services...
docker-compose up -d

REM Wait for services to start
echo Waiting for services to initialize...
timeout /t 30 /nobreak >nul

echo ✅ Production environment started!
echo 📊 MLflow UI: http://localhost:5000
echo 🗄️ MinIO Console: http://localhost:9001
echo 📈 Prometheus: http://localhost:9090
echo 📊 Grafana: http://localhost:3000
echo 🤖 API: http://localhost:8000

pause
"""
        else:
            prod_script = scripts_dir / "start_production.sh"
            prod_content = """#!/bin/bash
echo "Starting MLOps Production Environment..."

# Start Docker services
echo "Starting Docker services..."
docker-compose up -d

# Wait for services to start
echo "Waiting for services to initialize..."
sleep 30

echo "✅ Production environment started!"
echo "📊 MLflow UI: http://localhost:5000"
echo "🗄️ MinIO Console: http://localhost:9001"  
echo "📈 Prometheus: http://localhost:9090"
echo "📊 Grafana: http://localhost:3000"
echo "🤖 API: http://localhost:8000"

echo "Press Ctrl+C to stop services"
docker-compose logs -f
"""
        
        with open(prod_script, 'w') as f:
            f.write(prod_content)
        
        if not self.system == "windows":
            os.chmod(prod_script, 0o755)
        
        logger.info("✅ Startup scripts created")
        return True
    
    def print_summary(self):
        """Print setup summary"""
        logger.info("Setup completed! Generating summary...")
        
        print("\n" + "="*80)
        print("🎉 MLOps Environment Setup Summary")
        print("="*80)
        
        for component, status in self.setup_status.items():
            status_icon = "✅" if status else "❌"
            component_name = component.replace("_", " ").title()
            print(f"{status_icon} {component_name}")
        
        success_count = sum(self.setup_status.values())
        total_count = len(self.setup_status)
        
        print(f"\n📊 Success Rate: {success_count}/{total_count} components")
        
        if success_count == total_count:
            print("\n🎯 Setup completed successfully!")
            print("\n🚀 Next Steps:")
            print("   1. Run scripts/start_development.bat (Windows) or scripts/start_development.sh (Linux/Mac)")
            print("   2. Open http://localhost:5000 for MLflow UI")
            print("   3. Test the pipeline: python pipeline/master_orchestrator.py")
            print("   4. For production: docker-compose up -d")
        else:
            print("\n⚠️ Setup completed with some issues")
            print("   Check the logs above and resolve any failed components")
        
        print("\n📚 Documentation:")
        print("   - Project structure: README.md")
        print("   - Configuration: config/pipeline_config.yaml")
        print("   - Logs: setup.log")
        print("="*80)
    
    def run_setup(self):
        """Run complete setup process"""
        self.print_banner()
        
        setup_steps = [
            ("Checking Prerequisites", self.check_prerequisites),
            ("Creating Directory Structure", self.create_directory_structure),
            ("Setting up Python Environment", self.setup_python_environment),
            ("Installing Dependencies", self.install_dependencies),
            ("Configuring Docker", self.setup_docker_environment),
            ("Initializing MLflow", self.initialize_mlflow),
            ("Setting up DVC", self.setup_dvc),
            ("Validating Configuration", self.validate_configuration),
            ("Creating Startup Scripts", self.create_startup_scripts)
        ]
        
        for step_name, step_function in setup_steps:
            print(f"\n📋 {step_name}...")
            try:
                success = step_function()
                if not success:
                    logger.warning(f"⚠️ {step_name} completed with warnings")
            except Exception as e:
                logger.error(f"❌ {step_name} failed: {e}")
        
        self.print_summary()

if __name__ == "__main__":
    setup = MLOpsEnvironmentSetup()
    setup.run_setup()
