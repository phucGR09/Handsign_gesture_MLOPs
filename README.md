# 🤖 Hand Sign Detection MLOps Pipeline

## 🎯 Overview

Complete MLOps pipeline for hand sign detection using YOLO with automated training, evaluation, deployment, and monitoring.

## ⚡ Quick Start

### 1. Activate Environment

```bash
# Windows
.env\Scripts\activate

# Linux/Mac
source env/bin/activate
```

### 2. Quick Launch

```bash
python launcher.py
```

### 3. Test Everything

```bash
python test_pipeline.py
```

## 📁 Project Structure

```
handsign-mlops/
├── 🚀 launcher.py              # Quick start launcher
├── 🧪 test_pipeline.py         # Component tests
├── 📊 create_sample_data.py    # Sample data generator
├── 📖 USER_GUIDE.md           # Detailed documentation
├──
├── 📂 pipeline/               # MLOps Components
│   ├── data_pipeline/         # Data processing
│   ├── model_pipeline/        # Model training/evaluation
│   ├── ci_cd/                # Deployment automation
│   ├── monitoring/           # System monitoring
│   └── master_orchestrator.py # Main orchestrator
├──
├── 📂 config/                # Configuration
├── 📂 data/                  # Data storage
├── 📂 ml/                    # ML models
└── 📂 app/                   # Inference application
```

## 🛠️ Main Features

### ✅ Data Pipeline

- **Ingestion**: Automated data collection and organization
- **Validation**: Data quality checks and format validation
- **Augmentation**: Image augmentation for model training

### ✅ Model Pipeline

- **Training**: YOLO model training with hyperparameter optimization
- **Evaluation**: Model performance assessment and comparison
- **Registration**: Model versioning and registry management

### ✅ CI/CD Pipeline

- **Deployment**: Automated model deployment to staging/production
- **Testing**: Automated model validation and smoke tests
- **Rollback**: Safe deployment rollback capabilities

### ✅ Monitoring & Alerting

- **Metrics**: System and model performance monitoring
- **Alerts**: Automated alerting for system issues
- **Logging**: Comprehensive logging and audit trails

## 🚀 Usage Examples

### Basic Usage

```bash
# Test all components
python test_pipeline.py

# Create sample data
python create_sample_data.py

# Run monitoring
python pipeline/monitoring/pipeline_monitor.py
```

### Advanced Usage

```bash
# Manual pipeline execution
python pipeline/master_orchestrator.py

# Data processing only
python pipeline/data_pipeline/ingestion.py

# Model training only
python pipeline/model_pipeline/training.py
```

### Prefect Orchestration

```bash
# Start Prefect server
prefect server start

# Deploy flows
prefect deploy

# Trigger runs
prefect deployment run "MLOps-Manual-Trigger"
```

## 📊 Monitoring

### Prometheus Metrics

- Pipeline execution counts and duration
- Model accuracy and performance metrics
- System resource utilization
- Error rates and alerts

### Health Checks

```bash
# System health
python -c "from pipeline.monitoring.pipeline_monitor import collect_system_metrics; print(collect_system_metrics())"

# Pipeline status
python -c "from pipeline.master_orchestrator import check_pipeline_prerequisites; print(check_pipeline_prerequisites())"
```

## 🔧 Configuration

### Main Config: `config/config.yaml`

```yaml
data:
  classes: 28
  input_size: [640, 640]
  batch_size: 16

model:
  name: "yolo11n.pt"
  epochs: 50
  learning_rate: 0.001

mlflow:
  tracking_uri: "http://localhost:5000"
  experiment_name: "handsign_detection"
```

## 🐛 Troubleshooting

### Common Issues

1. **Import Errors**: Ensure virtual environment is activated
2. **Memory Issues**: Reduce batch_size in config
3. **CUDA Issues**: Check PyTorch CUDA installation
4. **MLflow Connection**: Start MLflow server first

### Debug Commands

```bash
# Check imports
python -c "import torch; print(f'PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}')"

# Test configuration
python -c "from config.config_loader import load_config; print(load_config())"

# Validate pipeline
python final_validation.py
```

## 🎯 Production Deployment

### Docker Deployment

```bash
# Build and start services
docker-compose up -d

# Check status
docker-compose ps
```

### Manual Deployment

```bash
# Deploy to staging
python pipeline/ci_cd/deploy.py --environment staging

# Deploy to production
python pipeline/ci_cd/deploy.py --environment production
```

## 📈 Model Performance

- **Baseline**: YOLOv11n with 28 hand sign classes
- **Target Accuracy**: >95% on validation set
- **Inference Speed**: <100ms per image
- **Model Size**: <20MB for edge deployment

## 🤝 Contributing

1. Test changes: `python test_pipeline.py`
2. Follow code style: Use black formatting
3. Update documentation: Modify USER_GUIDE.md
4. Add tests: Update test_pipeline.py

## 📞 Support

- 📋 Check `USER_GUIDE.md` for detailed instructions
- 🧪 Run `python test_pipeline.py` for health check
- 📊 Monitor at `http://localhost:9091/metrics`
- 🎛️ Prefect UI at `http://localhost:4200`

## 📄 License

MIT License - see LICENSE file for details

---

🚀 **Ready for Production MLOps!** 🚀
