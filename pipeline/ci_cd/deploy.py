# pipeline/ci_cd/deploy.py
"""
Deployment Pipeline for Hand Sign Recognition
Handles containerization and deployment automation
"""

from prefect import task, flow
import docker
import subprocess
import shutil
import json
import requests
import time
from pathlib import Path
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

@task
def prepare_deployment_artifacts(model_path, deployment_dir="deployment"):
    """Prepare artifacts for deployment"""
    deploy_path = Path(deployment_dir)
    deploy_path.mkdir(exist_ok=True)
    
    # Copy model files
    models_dir = deploy_path / "models"
    models_dir.mkdir(exist_ok=True)
    
    if Path(model_path).exists():
        shutil.copy2(model_path, models_dir / "best.pt")
        logger.info(f"Copied model to deployment: {model_path}")
    
    # Copy application files
    app_files = ["app/server.py", "app/inference.py", "app/utils.py", "requirements.txt"]
    
    for file_path in app_files:
        if Path(file_path).exists():
            dest_path = deploy_path / Path(file_path).name
            shutil.copy2(file_path, dest_path)
    
    # Create deployment manifest
    manifest = {
        "deployment_timestamp": datetime.now().isoformat(),
        "model_path": str(model_path),
        "model_size_mb": Path(model_path).stat().st_size / (1024*1024) if Path(model_path).exists() else 0,
        "app_files": app_files,
        "version": f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    }
    
    with open(deploy_path / "deployment_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    
    return str(deploy_path), manifest

@task
def build_docker_image(deployment_dir, tag="handsign:latest"):
    """Build Docker image with new model"""
    try:
        client = docker.from_env()
        
        # Create Dockerfile
        dockerfile_content = """
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    libgl1-mesa-glx \\
    libglib2.0-0 \\
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \\
    CMD curl -f http://localhost:8000/health || exit 1

# Run application
CMD ["python", "server.py"]
"""
        
        dockerfile_path = Path(deployment_dir) / "Dockerfile"
        with open(dockerfile_path, "w") as f:
            f.write(dockerfile_content)
        
        # Build image
        logger.info(f"Building Docker image: {tag}")
        image, build_logs = client.images.build(
            path=deployment_dir,
            tag=tag,
            pull=True,
            rm=True
        )
        
        image_info = {
            "image_id": image.id,
            "image_tags": image.tags,
            "image_size_mb": image.attrs['Size'] / (1024*1024),
            "build_timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Docker image built successfully: {image.id[:12]}")
        
        return image_info
        
    except Exception as e:
        logger.error(f"Docker build failed: {e}")
        raise

@task
def deploy_to_staging(image_info, staging_port=8001):
    """Deploy to staging environment"""
    try:
        client = docker.from_env()
        
        container_name = "handsign-staging"
        image_tag = image_info["image_tags"][0] if image_info["image_tags"] else image_info["image_id"]
        
        # Stop existing container
        try:
            existing_container = client.containers.get(container_name)
            existing_container.stop(timeout=10)
            existing_container.remove()
            logger.info(f"Removed existing staging container")
        except docker.errors.NotFound:
            logger.info("No existing staging container found")
        
        # Start new container
        container = client.containers.run(
            image_tag,
            name=container_name,
            ports={'8000/tcp': staging_port},
            detach=True,
            environment={
                "MODEL_PATH": "/app/models/best.pt",
                "ENVIRONMENT": "staging"
            },
            restart_policy={"Name": "unless-stopped"}
        )
        
        deployment_info = {
            "container_id": container.id,
            "container_name": container_name,
            "staging_port": staging_port,
            "staging_url": f"http://localhost:{staging_port}",
            "deployment_timestamp": datetime.now().isoformat(),
            "status": "deployed"
        }
        
        logger.info(f"Staging deployment successful")
        
        return deployment_info
        
    except Exception as e:
        logger.error(f"Staging deployment failed: {e}")
        raise

@task  
def run_health_checks(deployment_info, max_wait_time=60):
    """Run health checks on deployed container"""
    staging_url = deployment_info["staging_url"]
    
    logger.info(f"Running health checks on {staging_url}")
    
    start_time = time.time()
    
    while time.time() - start_time < max_wait_time:
        try:
            response = requests.get(f"{staging_url}/health", timeout=10)
            
            if response.status_code == 200:
                health_results = {
                    "status": "healthy",
                    "response_time_ms": response.elapsed.total_seconds() * 1000,
                    "check_timestamp": datetime.now().isoformat()
                }
                
                logger.info(f"Health check passed")
                return health_results
                
        except requests.RequestException:
            time.sleep(5)
    
    health_results = {
        "status": "unhealthy",
        "error": f"Health check failed after {max_wait_time}s",
        "check_timestamp": datetime.now().isoformat()
    }
    
    logger.error(f"Health check failed")
    return health_results

@flow(name="Deployment Pipeline")
def deployment_flow(model_path="runs/last/weights/best.pt", environment="staging"):
    """Complete deployment workflow"""
    logger.info(f"Starting deployment pipeline for {environment}")
    
    try:
        # 1. Prepare deployment artifacts
        deployment_dir, manifest = prepare_deployment_artifacts(model_path)
        
        # 2. Build Docker image
        image_info = build_docker_image(deployment_dir)
        
        # 3. Deploy to staging
        staging_deployment = deploy_to_staging(image_info)
        
        # 4. Run health checks
        health_results = run_health_checks(staging_deployment)
        
        deployment_summary = {
            "status": "completed",
            "environment": environment,
            "deployment_manifest": manifest,
            "image_info": image_info,
            "staging_deployment": staging_deployment,
            "health_results": health_results,
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Deployment completed: {staging_deployment['staging_url']}")
        
        return deployment_summary
        
    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        return {
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

if __name__ == "__main__":
    # Test deployment pipeline
    result = deployment_flow(environment="staging")
    if result["status"] == "completed":
        print(f"✅ Deployment completed")
    else:
        print(f"❌ Deployment failed: {result['error']}")
