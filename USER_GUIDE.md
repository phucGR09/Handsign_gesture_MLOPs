# 🤖 Hand Sign MLOps Pipeline - User Guide

## 🎯 Overview

Đây là hệ thống MLOps hoàn chỉnh cho nhận dạng cử chỉ tay với:

- ✅ Data pipeline (ingestion, validation, augmentation)
- ✅ Model pipeline (training, evaluation, deployment)
- ✅ Monitoring & alerting
- ✅ CI/CD automation

## 🚀 Quick Start

### 1. Kiểm tra Setup

```bash
# Activate environment
(.env)

# Test all components
python test_pipeline.py
```

### 2. Tạo dữ liệu mẫu

```bash
python create_sample_data.py
```

### 3. Chạy Pipeline

#### Option A: Test các component riêng lẻ

```bash
# Test data pipeline
python pipeline/data_pipeline/ingestion.py

# Test model training
python pipeline/model_pipeline/training.py

# Test monitoring
python pipeline/monitoring/pipeline_monitor.py
```

#### Option B: Chạy master pipeline

```bash
python pipeline/master_orchestrator.py
```

#### Option C: Sử dụng Prefect UI

```bash
# Start Prefect server
prefect server start

# Deploy pipeline (in another terminal)
prefect deploy

# Trigger manual run
prefect deployment run "MLOps-Manual-Trigger"
```

## 📁 Cấu trúc Project

```
handsign-mlops/
├── data/                   # Data storage
│   ├── raw/               # Raw incoming data
│   ├── processed/         # Processed training data
│   ├── incoming/          # New data for processing
│   └── archive/           # Archived data
├── ml/                    # ML models & training
│   ├── models/            # Saved models
│   └── yolo/              # YOLO configurations
├── pipeline/              # MLOps pipeline components
│   ├── data_pipeline/     # Data processing
│   ├── model_pipeline/    # Model training/eval
│   ├── ci_cd/            # Deployment
│   └── monitoring/        # System monitoring
├── config/               # Configuration files
├── logs/                # Application logs
└── app/                 # Inference application
```

## 🔧 Configuration

### config/config.yaml

```yaml
data:
  classes: 28 # Number of hand sign classes
  input_size: [640, 640] # Image input size
  batch_size: 16

model:
  name: "yolo11n.pt" # YOLO model
  epochs: 50
  learning_rate: 0.001

mlflow:
  tracking_uri: "http://localhost:5000"
  experiment_name: "handsign_detection"

monitoring:
  metrics_port: 9091 # Prometheus metrics port
  alert_threshold:
    cpu_usage: 90 # CPU alert threshold %
    memory_usage: 85 # Memory alert threshold %
```

## 📊 Monitoring

### Prometheus Metrics

- `pipeline_runs_total`: Total pipeline executions
- `training_duration_seconds`: Model training time
- `model_accuracy`: Current model accuracy
- `system_cpu_usage_percent`: System CPU usage
- `system_memory_usage_percent`: System memory usage

### Alerts

Tự động gửi alert khi:

- CPU usage > 90%
- Memory usage > 85%
- Pipeline execution fails
- Model accuracy drops significantly

## 🔄 Pipeline Triggers

### Automatic Triggers

1. **New Data**: Khi có data mới trong `data/incoming/`
2. **Performance Decline**: Khi model accuracy giảm
3. **Scheduled**: Chạy định kỳ (daily monitoring, weekly full pipeline)

### Manual Triggers

```bash
# Manual trigger with specific type
python -c "
from pipeline.master_orchestrator import mlops_master_pipeline
result = mlops_master_pipeline('manual')
print(f'Status: {result[\"master_pipeline_status\"]}')
"
```

## 🐛 Troubleshooting

### Common Issues

#### 1. Import Errors

```bash
# Ensure PYTHONPATH includes project root
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Or use full Python path
d:\LEARNING\CODE\handsign-mlops\env\Scripts\python.exe script.py
```

#### 2. Memory Issues

- Giảm batch_size trong config
- Close các process không cần thiết
- Monitor với `python test_pipeline.py`

#### 3. Model Training Fails

```bash
# Check CUDA availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"

# Check data format
python -c "from ultralytics import YOLO; print('YOLO OK')"
```

#### 4. MLflow Connection

```bash
# Start MLflow server
mlflow server --host 0.0.0.0 --port 5000

# Check connection
curl http://localhost:5000/health
```

## 📈 Advanced Usage

### Custom Pipeline Strategies

Modify `determine_pipeline_strategy()` in `master_orchestrator.py` để customize logic:

```python
def determine_pipeline_strategy(new_data, performance_declined, scheduled):
    strategy = {"run_training": False, "reason": ""}

    # Custom logic here
    if new_data:
        strategy["run_training"] = True
        strategy["reason"] = "New data detected"

    return strategy
```

### Adding New Components

1. Create new flow in appropriate pipeline folder
2. Import in `master_orchestrator.py`
3. Add to pipeline strategy logic
4. Update tests in `test_pipeline.py`

### Deployment

```bash
# Docker deployment
docker-compose up -d

# Manual deployment
python pipeline/ci_cd/deploy.py
```

## 📞 Support

- Check logs in `logs/` directory
- Run `python test_pipeline.py` for health check
- Monitor metrics at `http://localhost:9091/metrics`
- Review Prefect flows at `http://localhost:4200`
