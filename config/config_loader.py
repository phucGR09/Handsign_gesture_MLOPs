# config/config_loader.py
"""
Configuration Loader for MLOps Pipeline
Centralized configuration management with environment overrides
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional
import logging
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

@dataclass
class DataConfig:
    """Data pipeline configuration"""
    raw_data_dir: str
    processed_data_dir: str
    incoming_data_dir: str
    archive_data_dir: str
    classes: list
    train_split: float
    val_split: float
    test_split: float
    min_image_size: list
    max_image_size: list
    allowed_formats: list
    min_file_size_kb: int
    max_file_size_mb: int
    min_brightness: int
    max_brightness: int
    min_contrast: float
    blur_threshold: int

@dataclass
class ModelConfig:
    """Model configuration"""
    model_name: str
    input_size: int
    confidence_threshold: float
    iou_threshold: float
    epochs: int
    batch_size: int
    patience: int
    learning_rate: float
    weight_decay: float
    momentum: float
    hyperparameter_trials: int
    hyperparameter_timeout: int
    min_map50: float
    min_map50_95: float
    max_inference_time_ms: int

@dataclass
class MLflowConfig:
    """MLflow configuration"""
    tracking_uri: str
    experiment_name: str
    artifact_location: str
    model_name: str
    staging_stage: str
    production_stage: str
    log_models: bool
    log_artifacts: bool
    log_params: bool
    log_metrics: bool

@dataclass
class MonitoringConfig:
    """Monitoring configuration"""
    prometheus: dict
    alerts: dict
    health_checks: dict

class ConfigLoader:
    """Centralized configuration loader with environment variable overrides"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration loader
        
        Args:
            config_path: Path to configuration file
        """
        if config_path is None:
            config_path = Path(__file__).parent / "pipeline_config.yaml"
        
        self.config_path = Path(config_path)
        self._config = None
        self._load_config()
    
    def _load_config(self):
        """Load configuration from YAML file"""
        try:
            if not self.config_path.exists():
                raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
            
            with open(self.config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f)
            
            # Apply environment variable overrides
            self._apply_env_overrides()
            
            # Validate configuration
            self._validate_config()
            
            logger.info(f"Configuration loaded from {self.config_path}")
            
        except Exception as e:
            logger.error(f"Failed to load configuration: {e}")
            raise
    
    def _apply_env_overrides(self):
        """Apply environment variable overrides to configuration"""
        env_mappings = {
            # MLflow
            'MLFLOW_TRACKING_URI': ['mlflow', 'tracking_uri'],
            'MLFLOW_EXPERIMENT_NAME': ['mlflow', 'experiment_name'],
            
            # DVC/MinIO
            'MINIO_ENDPOINT': ['dvc', 'minio', 'endpoint_url'],
            'MINIO_ACCESS_KEY': ['dvc', 'minio', 'access_key_id'],
            'MINIO_SECRET_KEY': ['dvc', 'minio', 'secret_access_key'],
            'MINIO_BUCKET': ['dvc', 'minio', 'bucket_name'],
            
            # Model
            'MODEL_EPOCHS': ['model', 'epochs'],
            'MODEL_BATCH_SIZE': ['model', 'batch_size'],
            'MODEL_LEARNING_RATE': ['model', 'learning_rate'],
            
            # Monitoring
            'PROMETHEUS_HOST': ['monitoring', 'prometheus', 'host'],
            'PROMETHEUS_PORT': ['monitoring', 'prometheus', 'port'],
            
            # Performance
            'MAX_CONCURRENT_JOBS': ['performance', 'max_concurrent_jobs'],
            'TRAINING_TIMEOUT': ['performance', 'training_timeout'],
        }
        
        for env_var, config_path in env_mappings.items():
            value = os.getenv(env_var)
            if value is not None:
                # Navigate to nested dictionary
                current = self._config
                for key in config_path[:-1]:
                    current = current.setdefault(key, {})
                
                # Convert value to appropriate type
                final_key = config_path[-1]
                if final_key in current:
                    original_type = type(current[final_key])
                    try:
                        if original_type == bool:
                            current[final_key] = value.lower() in ('true', '1', 'yes', 'on')
                        elif original_type == int:
                            current[final_key] = int(value)
                        elif original_type == float:
                            current[final_key] = float(value)
                        else:
                            current[final_key] = value
                    except ValueError:
                        logger.warning(f"Failed to convert {env_var}={value} to {original_type}")
                        current[final_key] = value
                else:
                    current[final_key] = value
                
                logger.info(f"Applied environment override: {env_var} -> {'.'.join(config_path)}")
    
    def _validate_config(self):
        """Validate configuration values"""
        errors = []
        
        # Validate data splits
        data_config = self._config.get('data', {})
        splits = [
            data_config.get('train_split', 0),
            data_config.get('val_split', 0),
            data_config.get('test_split', 0)
        ]
        
        if abs(sum(splits) - 1.0) > 0.001:
            errors.append(f"Data splits must sum to 1.0, got {sum(splits)}")
        
        # Validate model parameters
        model_config = self._config.get('model', {})
        if model_config.get('batch_size', 0) <= 0:
            errors.append("Batch size must be positive")
        
        if model_config.get('epochs', 0) <= 0:
            errors.append("Epochs must be positive")
        
        # Validate thresholds
        if model_config.get('confidence_threshold', 0) <= 0:
            errors.append("Confidence threshold must be positive")
        
        if errors:
            raise ValueError(f"Configuration validation failed: {'; '.join(errors)}")
    
    def get_data_config(self) -> DataConfig:
        """Get data configuration as dataclass"""
        data_dict = self._config['data']
        return DataConfig(**data_dict)
    
    def get_model_config(self) -> ModelConfig:
        """Get model configuration as dataclass"""
        model_dict = self._config['model']
        return ModelConfig(**model_dict)
    
    def get_mlflow_config(self) -> MLflowConfig:
        """Get MLflow configuration as dataclass"""
        mlflow_dict = self._config['mlflow']
        return MLflowConfig(**mlflow_dict)
    
    def get_monitoring_config(self) -> MonitoringConfig:
        """Get monitoring configuration as dataclass"""
        monitoring_dict = self._config['monitoring']
        return MonitoringConfig(**monitoring_dict)
    
    def get(self, key_path: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        
        Args:
            key_path: Dot-separated path to configuration value (e.g., 'model.batch_size')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key_path.split('.')
        current = self._config
        
        try:
            for key in keys:
                current = current[key]
            return current
        except (KeyError, TypeError):
            return default
    
    def set(self, key_path: str, value: Any):
        """
        Set configuration value using dot notation
        
        Args:
            key_path: Dot-separated path to configuration value
            value: Value to set
        """
        keys = key_path.split('.')
        current = self._config
        
        for key in keys[:-1]:
            current = current.setdefault(key, {})
        
        current[keys[-1]] = value
        logger.info(f"Configuration updated: {key_path} = {value}")
    
    def get_section(self, section: str) -> Dict[str, Any]:
        """
        Get entire configuration section
        
        Args:
            section: Configuration section name
            
        Returns:
            Configuration section dictionary
        """
        return self._config.get(section, {})
    
    def save_config(self, output_path: Optional[str] = None):
        """
        Save current configuration to file
        
        Args:
            output_path: Output file path (defaults to original path)
        """
        if output_path is None:
            output_path = self.config_path
        
        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                yaml.dump(self._config, f, default_flow_style=False, indent=2)
            
            logger.info(f"Configuration saved to {output_path}")
            
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            raise
    
    def create_environment_config(self, environment: str = "development"):
        """
        Create environment-specific configuration
        
        Args:
            environment: Environment name (development, staging, production)
        """
        env_overrides = {
            "development": {
                "development.debug_mode": True,
                "development.verbose_logging": True,
                "model.epochs": 5,
                "model.batch_size": 4,
                "logging.level": "DEBUG"
            },
            "staging": {
                "development.debug_mode": False,
                "development.verbose_logging": False,
                "model.epochs": 50,
                "monitoring.alerts.model_accuracy_threshold": 0.75,
                "logging.level": "INFO"
            },
            "production": {
                "development.debug_mode": False,
                "development.verbose_logging": False,
                "model.epochs": 100,
                "monitoring.alerts.model_accuracy_threshold": 0.85,
                "logging.level": "WARNING",
                "security.mlflow_auth": True,
                "security.prometheus_auth": True
            }
        }
        
        if environment in env_overrides:
            for key_path, value in env_overrides[environment].items():
                self.set(key_path, value)
            
            # Save environment-specific config
            env_config_path = self.config_path.parent / f"pipeline_config_{environment}.yaml"
            self.save_config(env_config_path)
            
            logger.info(f"Created {environment} configuration: {env_config_path}")
        else:
            logger.warning(f"Unknown environment: {environment}")
    
    def validate_environment_setup(self) -> Dict[str, bool]:
        """
        Validate that the environment is properly set up
        
        Returns:
            Dictionary of validation results
        """
        validation_results = {
            "config_file_exists": self.config_path.exists(),
            "data_directories_exist": True,
            "model_directory_exists": True,
            "mlflow_accessible": False,
            "prometheus_accessible": False,
            "docker_available": False
        }
        
        try:
            # Check data directories
            data_config = self.get_data_config()
            for dir_name in ['raw_data_dir', 'processed_data_dir', 'incoming_data_dir', 'archive_data_dir']:
                dir_path = Path(getattr(data_config, dir_name))
                if not dir_path.exists():
                    validation_results["data_directories_exist"] = False
                    logger.warning(f"Data directory missing: {dir_path}")
            
            # Check model directory
            if not Path("ml").exists():
                validation_results["model_directory_exists"] = False
            
            # Check MLflow
            try:
                import requests
                mlflow_config = self.get_mlflow_config()
                response = requests.get(f"{mlflow_config.tracking_uri}/health", timeout=5)
                validation_results["mlflow_accessible"] = response.status_code == 200
            except:
                pass
            
            # Check Prometheus
            try:
                import requests
                monitoring_config = self.get_monitoring_config()
                prometheus_url = f"http://{monitoring_config.prometheus['host']}:{monitoring_config.prometheus['port']}"
                response = requests.get(f"{prometheus_url}/-/ready", timeout=5)
                validation_results["prometheus_accessible"] = response.status_code == 200
            except:
                pass
            
            # Check Docker
            try:
                import docker
                client = docker.from_env()
                client.ping()
                validation_results["docker_available"] = True
            except:
                pass
            
        except Exception as e:
            logger.error(f"Environment validation failed: {e}")
        
        return validation_results

# Global configuration instance
_config_loader = None

def get_config() -> ConfigLoader:
    """Get global configuration loader instance"""
    global _config_loader
    if _config_loader is None:
        _config_loader = ConfigLoader()
    return _config_loader

def reload_config():
    """Reload configuration from file"""
    global _config_loader
    _config_loader = None
    return get_config()

# Convenience functions
def get_data_config() -> DataConfig:
    """Get data configuration"""
    return get_config().get_data_config()

def get_model_config() -> ModelConfig:
    """Get model configuration"""
    return get_config().get_model_config()

def get_mlflow_config() -> MLflowConfig:
    """Get MLflow configuration"""
    return get_config().get_mlflow_config()

def get_monitoring_config() -> MonitoringConfig:
    """Get monitoring configuration"""
    return get_config().get_monitoring_config()

if __name__ == "__main__":
    # Test configuration loader
    config = ConfigLoader()
    
    print("✅ Configuration loaded successfully!")
    
    # Test validation
    validation_results = config.validate_environment_setup()
    print("\n📋 Environment Validation:")
    for check, result in validation_results.items():
        status = "✅" if result else "❌"
        print(f"{status} {check.replace('_', ' ').title()}: {'OK' if result else 'Failed'}")
    
    # Test dataclass conversion
    try:
        data_config = config.get_data_config()
        model_config = config.get_model_config()
        print(f"\n📊 Data classes: {len(data_config.classes)} classes")
        print(f"🤖 Model: {model_config.model_name} with {model_config.epochs} epochs")
    except Exception as e:
        print(f"❌ Dataclass conversion failed: {e}")
    
    # Create environment configs
    for env in ["development", "staging", "production"]:
        try:
            config.create_environment_config(env)
            print(f"✅ Created {env} configuration")
        except Exception as e:
            print(f"❌ Failed to create {env} configuration: {e}")

def load_config(config_path: str = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file (optional)
        
    Returns:
        Dict containing configuration
    """
    try:
        config_loader = ConfigLoader(config_path)
        return config_loader._config  # Use _config instead of config
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        # Return default config
        return {
            "data": {
                "classes": 28,
                "input_size": [640, 640],
                "batch_size": 16
            },
            "model": {
                "name": "yolo11n.pt",
                "epochs": 50,
                "learning_rate": 0.001
            },
            "mlflow": {
                "tracking_uri": "http://localhost:5000",
                "experiment_name": "handsign_detection"
            }
        }
