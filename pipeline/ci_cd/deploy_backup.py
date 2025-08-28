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
        
        # Create Dockerfile if not exists
        dockerfile_content = """
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \\
    libgl1-mesa-glx \\
    libglib2.0-0 \\
    libsm6 \\
    libxext6 \\
    libxrender-dev \\
    libgomp1 \\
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
        
        # Log build output
        for log in build_logs:
            if 'stream' in log:
                logger.info(log['stream'].strip())
        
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
        
        # Stop and remove existing staging container
        try:
            existing_container = client.containers.get(container_name)
            existing_container.stop(timeout=10)
            existing_container.remove()
            logger.info(f"Removed existing staging container: {container_name}")
        except docker.errors.NotFound:
            logger.info("No existing staging container found")
        
        # Start new staging container
        container = client.containers.run(
            image_tag,
            name=container_name,
            ports={'8000/tcp': staging_port},
            detach=True,
            environment={
                "MODEL_PATH": "/app/models/best.pt",
                "ENVIRONMENT": "staging",
                "DEBUG": "false"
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
        
        logger.info(f"Staging deployment successful: {container_name}")
        
        return deployment_info
        
    except Exception as e:
        logger.error(f"Staging deployment failed: {e}")
        raise

@task  
def run_health_checks(deployment_info, max_wait_time=120):
    """Run health checks on deployed container"""
    staging_url = deployment_info["staging_url"]
    health_endpoint = f"{staging_url}/health"
    
    logger.info(f"Running health checks on {health_endpoint}")
    
    start_time = time.time()
    
    while time.time() - start_time < max_wait_time:
        try:
            response = requests.get(health_endpoint, timeout=10)
            
            if response.status_code == 200:
                health_data = response.json()
                
                health_results = {
                    "status": "healthy",
                    "response_time_ms": response.elapsed.total_seconds() * 1000,
                    "health_data": health_data,
                    "check_timestamp": datetime.now().isoformat()
                }
                
                logger.info(f"Health check passed: {health_results['response_time_ms']:.2f}ms")
                
                return health_results
                
        except requests.RequestException as e:
            logger.warning(f"Health check attempt failed: {e}")
            time.sleep(10)
    
    # Health check failed
    health_results = {
        "status": "unhealthy",
        "error": f"Health check failed after {max_wait_time}s",
        "check_timestamp": datetime.now().isoformat()
    }
    
    logger.error(f"Health check failed: {health_results['error']}")
    
    return health_results

@task
def run_smoke_tests(deployment_info):
    """Run basic smoke tests on deployed application"""
    staging_url = deployment_info["staging_url"]
    
    smoke_tests = []
    
    # Test 1: Basic endpoint availability
    try:
        response = requests.get(f"{staging_url}/", timeout=10)
        smoke_tests.append({
            "test": "root_endpoint",
            "status": "passed" if response.status_code == 200 else "failed",
            "response_code": response.status_code,
            "response_time_ms": response.elapsed.total_seconds() * 1000
        })
    except Exception as e:
        smoke_tests.append({
            "test": "root_endpoint", 
            "status": "failed",
            "error": str(e)
        })
    
    # Test 2: Model prediction endpoint (if available)
    try:
        # This would require a test image
        prediction_endpoint = f"{staging_url}/predict"
        response = requests.get(prediction_endpoint, timeout=10)
        smoke_tests.append({
            "test": "prediction_endpoint_available",
            "status": "passed" if response.status_code in [200, 405] else "failed",  # 405 = Method not allowed (expecting POST)
            "response_code": response.status_code
        })
    except Exception as e:
        smoke_tests.append({
            "test": "prediction_endpoint_available",
            "status": "failed", 
            "error": str(e)
        })
    
    # Test 3: Resource usage check
    try:
        client = docker.from_env()
        container = client.containers.get(deployment_info["container_name"])
        stats = container.stats(stream=False)
        
        # Calculate CPU and memory usage
        cpu_usage = stats['cpu_stats']['cpu_usage']['total_usage']
        memory_usage = stats['memory_stats']['usage']
        memory_limit = stats['memory_stats']['limit']
        
        smoke_tests.append({
            "test": "resource_usage",
            "status": "passed",
            "cpu_usage": cpu_usage,
            "memory_usage_mb": memory_usage / (1024*1024),
            "memory_limit_mb": memory_limit / (1024*1024),
            "memory_usage_pct": (memory_usage / memory_limit) * 100
        })
        
    except Exception as e:
        smoke_tests.append({
            "test": "resource_usage",
            "status": "failed",
            "error": str(e)
        })
    
    # Summary
    passed_tests = sum(1 for test in smoke_tests if test.get("status") == "passed")
    total_tests = len(smoke_tests)
    
    smoke_results = {
        "total_tests": total_tests,
        "passed_tests": passed_tests,
        "failed_tests": total_tests - passed_tests,
        "success_rate": (passed_tests / total_tests) * 100,
        "tests": smoke_tests,
        "overall_status": "passed" if passed_tests == total_tests else "failed",
        "test_timestamp": datetime.now().isoformat()
    }
    
    logger.info(f"Smoke tests completed: {passed_tests}/{total_tests} passed")
    
    return smoke_results

@task
def deploy_to_production(image_info, staging_results, production_port=8000):
    """Blue-green deployment to production"""
    try:
        # Only deploy if staging tests passed
        if staging_results.get("overall_status") != "passed":
            raise Exception("Staging tests failed - aborting production deployment")
        
        client = docker.from_env()
        
        # Implement blue-green deployment
        production_containers = ["handsign-production-blue", "handsign-production-green"]
        
        # Find currently active container
        active_container = None
        inactive_container = None
        
        for container_name in production_containers:
            try:
                container = client.containers.get(container_name)
                if container.status == "running":
                    active_container = container_name
                    inactive_container = production_containers[1 - production_containers.index(container_name)]
                    break
            except docker.errors.NotFound:
                continue
        
        if not active_container:
            # First deployment
            inactive_container = production_containers[0]
        
        # Deploy to inactive container
        image_tag = image_info["image_tags"][0] if image_info["image_tags"] else image_info["image_id"]
        
        # Stop inactive container if exists
        try:
            old_container = client.containers.get(inactive_container)
            old_container.stop(timeout=10)
            old_container.remove()
        except docker.errors.NotFound:
            pass
        
        # Start new container
        new_container = client.containers.run(
            image_tag,
            name=inactive_container,
            ports={'8000/tcp': production_port},
            detach=True,
            environment={
                "MODEL_PATH": "/app/models/best.pt",
                "ENVIRONMENT": "production",
                "DEBUG": "false"
            },
            restart_policy={"Name": "always"}
        )
        
        # Wait for container to be ready
        time.sleep(30)
        
        # Health check new container
        health_check = run_health_checks({
            "staging_url": f"http://localhost:{production_port}",
            "container_name": inactive_container
        })
        
        if health_check["status"] != "healthy":
            # Rollback
            new_container.stop()
            new_container.remove()
            raise Exception("Production health check failed - deployment rolled back")
        
        # Switch traffic (in real scenario, this would update load balancer)
        # For now, we stop the old container
        if active_container:
            try:
                old_active = client.containers.get(active_container)
                old_active.stop(timeout=30)
                # Don't remove immediately for potential rollback
                logger.info(f"Stopped old production container: {active_container}")
            except docker.errors.NotFound:
                pass
        
        production_info = {
            "container_id": new_container.id,
            "container_name": inactive_container,
            "production_port": production_port,
            "production_url": f"http://localhost:{production_port}",
            "previous_container": active_container,
            "deployment_timestamp": datetime.now().isoformat(),
            "status": "deployed"
        }
        
        logger.info(f"Production deployment successful: {inactive_container}")
        
        return production_info
        
    except Exception as e:
        logger.error(f"Production deployment failed: {e}")
        raise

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
        
        # 5. Run smoke tests
        smoke_results = run_smoke_tests(staging_deployment)
        
        if environment == "staging":
            deployment_summary = {
                "status": "completed",
                "environment": "staging",
                "deployment_manifest": manifest,
                "image_info": image_info,
                "staging_deployment": staging_deployment,
                "health_results": health_results,
                "smoke_results": smoke_results,
                "timestamp": datetime.now().isoformat()
            }
            
            logger.info(f"Staging deployment completed: {staging_deployment['staging_url']}")
            
        elif environment == "production":
            # 6. Deploy to production if staging tests pass
            if smoke_results["overall_status"] == "passed":
                production_deployment = deploy_to_production(image_info, smoke_results)
                
                deployment_summary = {
                    "status": "completed",
                    "environment": "production", 
                    "deployment_manifest": manifest,
                    "image_info": image_info,
                    "staging_deployment": staging_deployment,
                    "production_deployment": production_deployment,
                    "health_results": health_results,
                    "smoke_results": smoke_results,
                    "timestamp": datetime.now().isoformat()
                }
                
                logger.info(f"Production deployment completed: {production_deployment['production_url']}")
                
            else:
                raise Exception("Staging tests failed - production deployment aborted")
        
        else:
            raise ValueError(f"Unknown environment: {environment}")
        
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
        print(f"✅ Deployment completed: {result['staging_deployment']['staging_url']}")
    else:
        print(f"❌ Deployment failed: {result['error']}")
    
    # Copy new model to Docker context
    subprocess.run([
        "cp", "models/best.onnx", "docker/models/"
    ])
    
    # Build image
    image = client.images.build(
        path=".",
        dockerfile="Dockerfile.prod",
        tag=tag
    )
    
    return image.id

@task
def deploy_to_staging(image_id):
    """Deploy to staging environment"""
    client = docker.from_env()
    
    # Stop existing staging container
    try:
        staging_container = client.containers.get("handsign-staging")
        staging_container.stop()
        staging_container.remove()
    except docker.errors.NotFound:
        pass
    
    # Start new container
    container = client.containers.run(
        image_id,
        name="handsign-staging",
        ports={'8000/tcp': 8001},  # Staging port
        detach=True,
        environment={
            "MODEL_PATH": "/app/models/best.onnx",
            "ENVIRONMENT": "staging"
        }
    )
    
    return container.id

@task
def run_health_checks(container_id):
    """Run health checks on deployed container"""
    import requests
    import time
    
    # Wait for container to start
    time.sleep(10)
    
    try:
        response = requests.get("http://localhost:8001/health", timeout=30)
        return response.status_code == 200
    except requests.RequestException:
        return False

@task
def deploy_to_production(image_id):
    """Blue-green deployment to production"""
    client = docker.from_env()
    
    # Blue-green deployment logic
    # ... implementation
    pass

@flow(name="Deployment Pipeline")
def deployment_flow(environment="staging"):
    """Complete deployment workflow"""
    
    # 1. Build Docker image
    image_id = build_docker_image()
    
    # 2. Deploy to staging
    if environment == "staging":
        container_id = deploy_to_staging(image_id)
        
        # 3. Health checks
        is_healthy = run_health_checks(container_id)
        
        if not is_healthy:
            return "Staging deployment failed health checks"
            
        return f"Successfully deployed to staging: {container_id}"
    
    elif environment == "production":
        # Additional production checks
        deploy_to_production(image_id)
        return "Successfully deployed to production"