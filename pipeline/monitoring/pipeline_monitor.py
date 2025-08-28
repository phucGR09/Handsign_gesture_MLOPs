# pipeline/monitoring/pipeline_monitor.py
"""
MLOps Pipeline Monitoring and Alerting System
Comprehensive monitoring for all pipeline components
"""

from prefect import task, flow
from prometheus_client import Counter, Histogram, Gauge, start_http_server
import smtplib
import json
import requests
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime, timedelta
from pathlib import Path
import logging
import time
import psutil
import docker

logger = logging.getLogger(__name__)

# Prometheus Metrics
pipeline_runs = Counter('pipeline_runs_total', 'Total pipeline runs', ['pipeline', 'status'])
training_duration = Histogram('training_duration_seconds', 'Training duration in seconds')
model_accuracy = Gauge('model_accuracy', 'Current model accuracy')
dataset_size = Gauge('dataset_size_total', 'Total dataset size')
system_cpu_usage = Gauge('system_cpu_usage_percent', 'System CPU usage percentage')
system_memory_usage = Gauge('system_memory_usage_percent', 'System memory usage percentage')

@task
def collect_system_metrics():
    """Collect system resource metrics"""
    try:
        # CPU usage
        cpu_percent = psutil.cpu_percent(interval=1)
        system_cpu_usage.set(cpu_percent)
        
        # Memory usage
        memory = psutil.virtual_memory()
        system_memory_usage.set(memory.percent)
        
        metrics = {
            "cpu_usage_percent": cpu_percent,
            "memory_usage_percent": memory.percent,
            "memory_available_gb": memory.available / (1024**3),
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"System metrics: CPU {cpu_percent:.1f}%, Memory {memory.percent:.1f}%")
        
        return metrics
        
    except Exception as e:
        logger.error(f"Failed to collect system metrics: {e}")
        return {}

@task
def log_pipeline_metrics(pipeline_name, status, duration=None, accuracy=None):
    """Log pipeline metrics to Prometheus"""
    try:
        pipeline_runs.labels(pipeline=pipeline_name, status=status).inc()
        
        if duration:
            training_duration.observe(duration)
        
        if accuracy:
            model_accuracy.set(accuracy)
        
        logger.info(f"Pipeline metrics logged: {pipeline_name} - {status}")
        
        return {
            "pipeline": pipeline_name,
            "status": status,
            "duration": duration,
            "accuracy": accuracy,
            "logged_at": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Failed to log pipeline metrics: {e}")
        return {"error": str(e)}

@task
def send_pipeline_alert(subject, message, recipients=None):
    """Send alert notifications"""
    try:
        alert_data = {
            "subject": subject,
            "message": message,
            "recipients": recipients or ["admin@handsign.com"],
            "timestamp": datetime.now().isoformat()
        }
        
        # Log alert (in production, implement actual email/Slack sending)
        logger.warning(f"ALERT: {subject} - {message}")
        
        # Save alert to file
        alerts_dir = Path("monitoring/alerts")
        alerts_dir.mkdir(parents=True, exist_ok=True)
        
        alert_file = alerts_dir / f"alert_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(alert_file, 'w') as f:
            json.dump(alert_data, f, indent=2)
        
        return alert_data
        
    except Exception as e:
        logger.error(f"Failed to send alert: {e}")
        return {"error": str(e)}

@flow(name="Pipeline Monitoring")
def pipeline_monitoring_flow():
    """Basic pipeline monitoring workflow"""
    logger.info("Starting pipeline monitoring")
    
    try:
        # Collect metrics
        system_metrics = collect_system_metrics()
        
        # Check for alerts (but don't fail the flow if alerts fail)
        alerts = []
        
        try:
            if system_metrics.get("cpu_usage_percent", 0) > 90:
                alert_result = send_pipeline_alert(
                    "High CPU Usage",
                    f"CPU usage is at {system_metrics['cpu_usage_percent']:.1f}%",
                    ["admin@example.com"]  # Default recipients
                )
                if alert_result and not alert_result.get("error"):
                    alerts.append(alert_result)
        except Exception as e:
            logger.error(f"Failed to send CPU alert: {e}")
        
        try:
            if system_metrics.get("memory_usage_percent", 0) > 85:
                alert_result = send_pipeline_alert(
                    "High Memory Usage", 
                    f"Memory usage is at {system_metrics['memory_usage_percent']:.1f}%",
                    ["admin@example.com"]  # Default recipients
                )
                if alert_result and not alert_result.get("error"):
                    alerts.append(alert_result)
        except Exception as e:
            logger.error(f"Failed to send memory alert: {e}")
        
        summary = {
            "status": "completed",
            "system_metrics": system_metrics,
            "alerts_count": len(alerts),
            "timestamp": datetime.now().isoformat()
        }
        
        logger.info(f"Monitoring completed: {len(alerts)} alerts")
        
        return summary
        
    except Exception as e:
        logger.error(f"Monitoring failed: {e}")
        return {
            "status": "failed",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }

def start_prometheus_server(port=9091):
    """Start Prometheus metrics server"""
    try:
        start_http_server(port)
        logger.info(f"Prometheus server started on port {port}")
    except Exception as e:
        logger.error(f"Failed to start Prometheus server: {e}")

if __name__ == "__main__":
    # Start monitoring
    start_prometheus_server()
    result = pipeline_monitoring_flow()
    print(f"Monitoring status: {result['status']}")

@task
def log_pipeline_metrics(pipeline_name, status, duration=None, accuracy=None):
    """Log pipeline metrics to Prometheus"""
    pipeline_runs.labels(pipeline=pipeline_name, status=status).inc()
    
    if duration:
        training_duration.observe(duration)
    if accuracy:
        model_accuracy.set(accuracy)
    # Implementation depends on your email provider
    pass