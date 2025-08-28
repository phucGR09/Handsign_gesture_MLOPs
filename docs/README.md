# MLOps Pipeline for Hand Sign Recognition

## 🎯 Project Overview

This project implements a complete MLOps pipeline for hand sign recognition using YOLOv11. The pipeline includes automated data processing, model training, evaluation, deployment, and monitoring.

## 🚀 Quick Start

### 1. Setup Environment

```bash
# Clone and navigate to project
cd handsign-mlops

# Run automated setup
python setup_environment.py
```

### 2. Start Development Environment

**Windows:**

```cmd
scripts\start_development.bat
```

**Linux/Mac:**

```bash
./scripts/start_development.sh
```

### 3. Test Pipeline

```bash
# Activate environment
# Windows: env\Scripts\activate
# Linux/Mac: source env/bin/activate

# Run master pipeline
python pipeline/master_orchestrator.py
```

## 📋 Project Structure

```
handsign-mlops/
├── app/                    # Web application
│   ├── inference.py        # Model inference
│   ├── server.py          # FastAPI server
│   ├── utils.py           # Utilities
│   └── webcam.py          # Webcam interface
├── config/                 # Configuration files
│   ├── pipeline_config.yaml    # Main configuration
│   └── config_loader.py        # Configuration loader
├── data/                   # Data directories
│   ├── raw/               # Raw datasets
│   ├── processed/         # Processed datasets
│   ├── incoming/          # New data for processing
│   └── archive/           # Archived datasets
├── ml/                     # ML components
│   ├── train.py           # Training script
│   ├── eval.py            # Evaluation script
│   ├── export.py          # Model export
│   └── models/            # Saved models
├── pipeline/               # MLOps pipeline
│   ├── data_pipeline/     # Data processing
│   │   ├── ingestion.py   # Data ingestion
│   │   ├── validation.py  # Data validation
│   │   └── augmentation.py # Data augmentation
│   ├── model_pipeline/    # Model pipeline
│   │   ├── training.py    # Automated training
│   │   └── evaluation.py  # Model evaluation
│   ├── ci_cd/             # CI/CD pipeline
│   │   └── deploy.py      # Deployment automation
│   ├── monitoring/        # Monitoring
│   │   └── pipeline_monitor.py # Pipeline monitoring
│   └── master_orchestrator.py # Master pipeline
├── scripts/               # Utility scripts
│   ├── start_development.bat   # Development startup (Windows)
│   ├── start_development.sh    # Development startup (Linux/Mac)
│   ├── start_production.bat    # Production startup (Windows)
│   └── start_production.sh     # Production startup (Linux/Mac)
├── docker-compose.yml     # Docker services
├── Dockerfile.app         # Application Docker
├── Dockerfile.train       # Training Docker
├── requirements.txt       # Python dependencies
├── dvc.yaml              # DVC pipeline
├── params.yaml           # Parameters
└── setup_environment.py  # Environment setup
```

## 🛠 Technology Stack

### Core ML Framework

- **YOLOv11**: Object detection model
- **PyTorch 2.5.1**: Deep learning framework
- **Ultralytics**: YOLO implementation

### MLOps Tools

- **MLflow**: Experiment tracking and model registry
- **DVC**: Data version control
- **Prefect**: Pipeline orchestration
- **Docker**: Containerization

### Data Processing

- **OpenCV**: Image processing
- **Albumentations**: Data augmentation
- **Pandas**: Data manipulation

### Monitoring & Deployment

- **Prometheus**: Metrics collection
- **Grafana**: Visualization
- **FastAPI**: API framework
- **Streamlit**: Web interface

### Storage & Infrastructure

- **MinIO**: S3-compatible object storage
- **Docker Compose**: Multi-container orchestration

## 📊 Pipeline Components

### 1. Data Pipeline

- **Ingestion**: Automated data collection and organization
- **Validation**: Data quality checks and validation
- **Augmentation**: Advanced data augmentation techniques

### 2. Model Pipeline

- **Training**: Automated hyperparameter tuning and training
- **Evaluation**: Comprehensive model evaluation and comparison
- **Registry**: Model versioning and lifecycle management

### 3. CI/CD Pipeline

- **Testing**: Automated testing and validation
- **Deployment**: Docker-based deployment automation
- **Staging**: Multi-environment deployment

### 4. Monitoring Pipeline

- **System Metrics**: Resource utilization monitoring
- **Model Performance**: Real-time performance tracking
- **Alerting**: Automated alert system

## 🎯 Dataset Information

### Classes (28 total)

- **Letters**: A-Z (26 classes)
- **Special**: del, space (2 classes)

### Data Format

- **Images**: JPG/PNG format, minimum 224x224
- **Labels**: YOLO format bounding boxes
- **Split**: 70% train, 20% validation, 10% test

## 🔧 Configuration

### Main Configuration File

`config/pipeline_config.yaml` contains all pipeline settings:

```yaml
# Model settings
model:
  model_name: "yolo11n.pt"
  epochs: 100
  batch_size: 16
  confidence_threshold: 0.25

# Data settings
data:
  train_split: 0.7
  val_split: 0.2
  test_split: 0.1

# Performance thresholds
model:
  min_map50: 0.85
  max_inference_time_ms: 100
```

### Environment Variables

Key environment variables for production:

```bash
# MLflow
MLFLOW_TRACKING_URI=http://localhost:5000
MLFLOW_EXPERIMENT_NAME=handsign-detection

# MinIO/S3
MINIO_ENDPOINT=http://localhost:9000
MINIO_ACCESS_KEY=minioadmin
MINIO_SECRET_KEY=minioadmin

# Model settings
MODEL_EPOCHS=100
MODEL_BATCH_SIZE=16
```

## 🚀 Usage Examples

### 1. Data Processing

```python
from pipeline.data_pipeline.ingestion import data_ingestion_flow
from pipeline.data_pipeline.validation import data_validation_flow

# Process new data
ingestion_result = data_ingestion_flow()
validation_result = data_validation_flow()
```

### 2. Model Training

```python
from pipeline.model_pipeline.training import auto_training_flow

# Automated training with hyperparameter tuning
training_result = auto_training_flow()
model_path = training_result["training_results"]["model_path"]
```

### 3. Model Evaluation

```python
from pipeline.model_pipeline.evaluation import model_evaluation_flow

# Comprehensive evaluation
evaluation_result = model_evaluation_flow(model_path="path/to/model.pt")
```

### 4. Deployment

```python
from pipeline.ci_cd.deploy import deployment_flow

# Deploy to staging
deployment_result = deployment_flow(
    model_path="path/to/model.pt",
    environment="staging"
)
```

### 5. Complete Pipeline

```python
from pipeline.master_orchestrator import mlops_master_pipeline

# Run complete MLOps pipeline
result = mlops_master_pipeline(trigger_type="manual")
```

## 📈 Monitoring & Metrics

### Available Metrics

- **System Metrics**: CPU, Memory, Disk usage
- **Model Metrics**: mAP50, mAP50-95, inference time
- **Pipeline Metrics**: Success rate, execution time
- **Data Metrics**: Dataset size, quality scores

### Monitoring URLs

- **MLflow UI**: http://localhost:5000
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000
- **MinIO Console**: http://localhost:9001

## 🐳 Docker Usage

### Development

```bash
# Start all services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

### Production Deployment

```bash
# Build and deploy
docker-compose -f docker-compose.prod.yml up -d

# Scale services
docker-compose scale handsign-app=3
```

## 🧪 Testing

### Run Tests

```bash
# Activate environment
source env/bin/activate  # Linux/Mac
# or
env\Scripts\activate     # Windows

# Run all tests
pytest tests/

# Run specific test
pytest tests/test_pipeline.py
```

### Pipeline Testing

```bash
# Test individual components
python -m pipeline.data_pipeline.ingestion
python -m pipeline.model_pipeline.training
python -m pipeline.monitoring.pipeline_monitor

# Test complete pipeline
python pipeline/master_orchestrator.py
```

## 🔍 Troubleshooting

### Common Issues

1. **MLflow Connection Error**

   ```bash
   # Start MLflow server
   mlflow server --host 0.0.0.0 --port 5000
   ```

2. **Docker Permission Error**

   ```bash
   # Add user to docker group (Linux)
   sudo usermod -aG docker $USER
   ```

3. **CUDA/GPU Issues**

   ```bash
   # Check CUDA installation
   nvidia-smi

   # Install CUDA-compatible PyTorch
   pip install torch==2.5.1+cu121 -f https://download.pytorch.org/whl/torch_stable.html
   ```

4. **Port Conflicts**

   ```bash
   # Check port usage
   netstat -tulpn | grep :5000

   # Kill process using port
   sudo kill -9 <PID>
   ```

### Log Files

- **Setup**: `setup.log`
- **Pipeline**: `logs/pipeline.log`
- **Errors**: `logs/errors.log`
- **Performance**: `logs/performance.log`

## 📚 API Documentation

### FastAPI Endpoints

#### Health Check

```http
GET /health
```

#### Predict

```http
POST /predict
Content-Type: multipart/form-data

{
  "file": <image_file>
}
```

#### Model Info

```http
GET /model/info
```

#### Metrics

```http
GET /metrics
```

### Streamlit Interface

```bash
# Start Streamlit app
streamlit run app/webcam.py
```

Access at: http://localhost:8501

## 🔄 Pipeline Schedules

### Automated Schedules

- **Daily Monitoring**: 2:00 AM daily
- **Weekly Full Pipeline**: 1:00 AM Sundays
- **Monthly Retraining**: 1st of each month

### Manual Triggers

```python
# Trigger based on new data
mlops_master_pipeline(trigger_type="new_data")

# Trigger based on performance decline
mlops_master_pipeline(trigger_type="performance_decline")

# Manual trigger
mlops_master_pipeline(trigger_type="manual")
```

## 🤝 Contributing

1. Fork the repository
2. Create feature branch: `git checkout -b feature/your-feature`
3. Commit changes: `git commit -am 'Add some feature'`
4. Push to branch: `git push origin feature/your-feature`
5. Create Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- YOLOv11 by Ultralytics
- MLflow community
- Prefect team
- Open source contributors

## 📞 Support

For issues and questions:

1. Check the troubleshooting section
2. Review log files
3. Create an issue on GitHub
4. Check MLOps documentation

---

**Happy MLOps! 🚀**
