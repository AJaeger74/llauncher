# Basalt Integration Deployment Guide

## Overview

This guide provides step-by-step instructions for deploying the Basalt integration into llauncher, covering installation, configuration, and production deployment.

## Table of Contents

1. [Prerequisites](#prerequisites)
2. [Installation](#installation)
3. [Configuration](#configuration)
4. [Deployment Options](#deployment-options)
5. [Production Setup](#production-setup)
6. [Monitoring](#monitoring)
7. [Troubleshooting](#troubleshooting)

## Prerequisites

### System Requirements

- **Python**: 3.8 or higher
- **llauncher**: Latest version with Basalt support
- **Basalt**: v0.7.0 or higher
- **Operating System**: Linux, macOS, or Windows

### Dependencies

```bash
# Core dependencies
pip install psutil requests pyyaml

# Optional dependencies for enhanced features
pip install prometheus-client  # For Prometheus metrics
pip install docker  # For Docker deployment
pip install systemd  # For systemd integration
```

### System Setup

1. **Install Basalt**:
   ```bash
   # Download Basalt
   wget https://github.com/your-org/basalt/releases/download/v0.7.0/basalt-v0.7.0-linux-x64.tar.gz
   tar -xzf basalt-v0.7.0-linux-x64.tar.gz
   cd basalt-v0.7.0-linux-x64
   
   # Install Basalt
   sudo cp bin/basalt /usr/local/bin/
   sudo chmod +x /usr/local/bin/basalt
   ```

2. **Install llauncher**:
   ```bash
   # Clone llauncher repository
   git clone https://github.com/your-org/llauncher.git
   cd llauncher
   
   # Install llauncher
   pip install -r requirements.txt
   python setup.py install
   ```

## Installation

### Method 1: Package Installation

```bash
# Install from package
pip install basalt-llauncher-integration

# Or install from source
git clone https://github.com/your-org/basalt-integration.git
cd basalt-integration
python setup.py install
```

### Method 2: Manual Installation

```bash
# Copy integration files
cp basalt_integration.py /usr/local/lib/python3.x/site-packages/
cp llauncher_integration.py /usr/local/lib/python3.x/site-packages/

# Make files executable
chmod +x /usr/local/lib/python3.x/site-packages/basalt_integration.py
chmod +x /usr/local/lib/python3.x/site-packages/llauncher_integration.py
```

### Method 3: Docker Installation

```dockerfile
FROM python:3.9-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install psutil requests pyyaml prometheus-client

# Copy integration files
COPY basalt_integration.py /usr/local/lib/python3.9/site-packages/
COPY llauncher_integration.py /usr/local/lib/python3.9/site-packages/

# Download and install Basalt
RUN wget https://github.com/your-org/basalt/releases/download/v0.7.0/basalt-v0.7.0-linux-x64.tar.gz && \
    tar -xzf basalt-v0.7.0-linux-x64.tar.gz && \
    cp basalt-v0.7.0-linux-x64/bin/basalt /usr/local/bin/ && \
    chmod +x /usr/local/bin/basalt

# Set working directory
WORKDIR /app

# Copy application files
COPY . .

# Expose ports
EXPOSE 8080 9090

# Run application
CMD ["python", "app.py"]
```

## Configuration

### Basic Configuration

Create `basalt_config.json`:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen3.8-Flash-Next-GGUF/model.gguf",
      "gpu": "0",
      "kv": "q4_0"
    }
  ],
  "engine": {
    "n_ctx": 4096,
    "n_batch": 512,
    "n_gpu_layers": -1,
    "gpu_mode": "tensor"
  },
  "server": {
    "host": "0.0.0.0",
    "port": 8080
  }
}
```

### Advanced Configuration

Create `advanced_config.json`:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen3.8-Flash-Next-GGUF/model.gguf",
      "gpu": "0",
      "kv": "q4_0"
    },
    {
      "model": "models/DeepSeek-V4.1-Flash/model.gguf",
      "gpu": "1",
      "kv": "q4_0"
    }
  ],
  "engine": {
    "n_ctx": 8192,
    "n_batch": 1024,
    "n_gpu_layers": -1,
    "gpu_mode": "pipeline"
  },
  "server": {
    "host": "0.0.0.0",
    "port": 8080
  },
  "monitoring": {
    "health_check_interval": 30,
    "metrics_port": 9090,
    "log_level": "INFO"
  }
}
```

### llauncher Configuration

Create `llauncher_config.yaml`:

```yaml
llauncher:
  endpoint: "http://localhost:8080"
  process_manager: "subprocess"
  health_check_interval: 30
  
basalt:
  binary: "/usr/local/bin/basalt"
  config_file: "basalt_config.json"
  startup_timeout: 60
  shutdown_timeout: 30
  
monitoring:
  metrics_port: 9090
  log_level: "INFO"
  health_endpoint: "/health"
  
models:
  - name: "qwen"
    path: "models/Qwen3.8-Flash-Next-GGUF/model.gguf"
    gpu: "0"
  - name: "deepseek"
    path: "models/DeepSeek-V4.1-Flash/model.gguf"
    gpu: "1"
```

## Deployment Options

### Option 1: Standalone Deployment

```python
from llauncher_integration import quick_llauncher_integration

# Quick setup
integration = quick_llauncher_integration(
    "basalt_config.json",
    llauncher_endpoint="http://localhost:8080",
    basalt_binary="basalt"
)

print(f"Integration status: {integration.get_status()}")
```

### Option 2: Docker Deployment

```dockerfile
# Dockerfile
FROM python:3.9-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy application
COPY . .

# Expose ports
EXPOSE 8080 9090

# Run application
CMD ["python", "app.py"]
```

```yaml
# docker-compose.yml
version: '3.8'
services:
  basalt:
    build: .
    ports:
      - "8080:8080"
      - "9090:9090"
    volumes:
      - ./models:/app/models
      - ./config:/app/config
    environment:
      - LLANCHER_ENDPOINT=http://llauncher:8080
      - BASALT_BINARY=/usr/local/bin/basalt
    depends_on:
      - llauncher
  
  llauncher:
    image: llauncher:latest
    ports:
      - "8081:8080"
    volumes:
      - ./llauncher_config:/app/config
```

### Option 3: Systemd Deployment

```ini
# /etc/systemd/system/basalt.service
[Unit]
Description=Basalt LLM Server
After=network.target

[Service]
Type=simple
User=basalt
Group=basalt
WorkingDirectory=/opt/basalt
ExecStart=/usr/local/bin/basalt serve --config /opt/basalt/config.json
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

```ini
# /etc/systemd/system/llauncher-integration.service
[Unit]
Description=Basalt-llauncher Integration
After=basalt.service network.target

[Service]
Type=simple
User=basalt
Group=basalt
WorkingDirectory=/opt/basalt-integration
ExecStart=/usr/bin/python3 /opt/basalt-integration/app.py
Restart=always
RestartSec=10
Environment=LLANCHER_ENDPOINT=http://localhost:8080

[Install]
WantedBy=multi-user.target
```

## Production Setup

### Production Configuration

Create `production_config.json`:

```json
{
  "version": 2,
  "models": [
    {
      "model": "models/Qwen3.8-Flash-Next-GGUF/model.gguf",
      "gpu": "0,1",
      "kv": "q4_0"
    }
  ],
  "engine": {
    "n_ctx": 16384,
    "n_batch": 2048,
    "n_gpu_layers": -1,
    "gpu_mode": "pipeline"
  },
  "server": {
    "host": "0.0.0.0",
    "port": 8080
  },
  "monitoring": {
    "health_check_interval": 15,
    "metrics_port": 9090,
    "log_level": "WARNING"
  }
}
```

### Production Deployment Script

```bash
#!/bin/bash
# deploy_basalt.sh

set -e

echo "Deploying Basalt integration..."

# Create directories
sudo mkdir -p /opt/basalt
sudo mkdir -p /opt/basalt-integration
sudo mkdir -p /var/log/basalt

# Copy files
sudo cp basalt_config.json /opt/basalt/
sudo cp basalt_integration.py /opt/basalt-integration/
sudo cp llauncher_integration.py /opt/basalt-integration/

# Set permissions
sudo chown -R basalt:basalt /opt/basalt
sudo chown -R basalt:basalt /opt/basalt-integration
sudo chown -R basalt:basalt /var/log/basalt

# Install systemd services
sudo cp basalt.service /etc/systemd/system/
sudo cp llauncher-integration.service /etc/systemd/system/

# Reload systemd
sudo systemctl daemon-reload

# Enable services
sudo systemctl enable basalt.service
sudo systemctl enable llauncher-integration.service

# Start services
sudo systemctl start basalt.service
sudo systemctl start llauncher-integration.service

echo "Basalt integration deployed successfully!"
```

### Production Monitoring

```python
# production_monitor.py
import time
import logging
from llauncher_integration import create_llauncher_integration

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('/var/log/basalt/integration.log'),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def monitor_integration():
    """Monitor integration continuously"""
    integration = create_llauncher_integration({
        "llauncher_endpoint": "http://localhost:8080",
        "health_check_interval": 15
    })
    
    while True:
        try:
            # Health check
            health = integration.health_check()
            logger.info(f"Health check: {health['status']}")
            
            # Collect metrics
            metrics = integration.collect_metrics()
            logger.info(f"Metrics collected: {len(metrics)}")
            
            # Export metrics
            prometheus_metrics = integration.export_metrics("prometheus")
            logger.debug(f"Prometheus metrics:\n{prometheus_metrics}")
            
            # Wait before next check
            time.sleep(15)
            
        except Exception as e:
            logger.error(f"Monitoring error: {e}")
            time.sleep(30)

if __name__ == "__main__":
    monitor_integration()
```

## Monitoring

### Health Monitoring

```python
from llauncher_integration import LlauncherHealthMonitor, LlauncherBasaltConfig

config = LlauncherBasaltConfig()
monitor = LlauncherHealthMonitor(config)

# Check health
health = monitor.check_integration_health(process_manager)
print(f"Health status: {health['status']}")
print(f"Checks: {health['checks']}")
```

### Metrics Monitoring

```python
from llauncher_integration import LlauncherMetricsCollector

collector = LlauncherMetricsCollector(config)

# Collect metrics
metrics = collector.collect_metrics(process_manager, health_monitor)
print(f"Metrics: {metrics}")

# Export Prometheus metrics
prometheus_output = collector.export_prometheus_metrics()
print(f"Prometheus metrics:\n{prometheus_output}")
```

### Prometheus Integration

```yaml
# prometheus.yml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'basalt'
    static_configs:
      - targets: ['localhost:9090']
    metrics_path: '/metrics'
    scrape_interval: 15s
```

### Grafana Dashboard

```json
{
  "dashboard": {
    "title": "Basalt Integration Dashboard",
    "panels": [
      {
        "title": "Process Status",
        "type": "stat",
        "targets": [
          {
            "expr": "basalt_process_status",
            "legendFormat": "Process Status"
          }
        ]
      },
      {
        "title": "Memory Usage",
        "type": "graph",
        "targets": [
          {
            "expr": "basalt_memory_mb",
            "legendFormat": "Memory (MB)"
          }
        ]
      },
      {
        "title": "CPU Usage",
        "type": "graph",
        "targets": [
          {
            "expr": "basalt_cpu_percent",
            "legendFormat": "CPU (%)"
          }
        ]
      },
      {
        "title": "Health Status",
        "type": "stat",
        "targets": [
          {
            "expr": "basalt_health_status",
            "legendFormat": "Health Status"
          }
        ]
      }
    ]
  }
}
```

## Troubleshooting

### Common Issues

1. **Process won't start**
   ```bash
   # Check Basalt binary
   which basalt
   basalt --version
   
   # Check configuration
   python -c "import json; json.load(open('basalt_config.json'))"
   
   # Check permissions
   ls -la /usr/local/bin/basalt
   ```

2. **Health checks failing**
   ```bash
   # Check process status
   ps aux | grep basalt
   
   # Check network connectivity
   curl http://localhost:8080/health
   
   # Check logs
   tail -f /var/log/basalt/integration.log
   ```

3. **Memory issues**
   ```bash
   # Check memory usage
   free -h
   top -p $(pgrep basalt)
   
   # Adjust configuration
   # Reduce n_ctx or n_batch if memory is limited
   ```

### Debug Mode

```python
import logging

# Enable debug logging
logging.basicConfig(level=logging.DEBUG)

# Run integration with debug
integration = create_llauncher_integration()
integration.connect("basalt_config.json")
```

### Log Analysis

```bash
# Check integration logs
grep -i error /var/log/basalt/integration.log

# Monitor real-time logs
tail -f /var/log/basalt/integration.log

# Analyze health check patterns
grep "health_check" /var/log/basalt/integration.log
```

## Performance Tuning

### Context Length Optimization

```python
# For different use cases
configs = {
    "chat": {"n_ctx": 4096, "n_batch": 512},
    "document": {"n_ctx": 16384, "n_batch": 1024},
    "code": {"n_ctx": 8192, "n_batch": 768}
}
```

### GPU Optimization

```python
# GPU configurations
gpu_configs = {
    "single_gpu": {"gpu": "0", "n_gpu_layers": -1},
    "multi_gpu": {"gpu": "0,1", "n_gpu_layers": -1},
    "cpu_only": {"gpu": "", "n_gpu_layers": 0}
}
```

### Memory Optimization

```python
# Memory-optimized configurations
memory_configs = {
    "low_memory": {"n_ctx": 2048, "n_batch": 256, "n_gpu_layers": 2},
    "balanced": {"n_ctx": 4096, "n_batch": 512, "n_gpu_layers": -1},
    "high_performance": {"n_ctx": 8192, "n_batch": 1024, "n_gpu_layers": -1}
}
```

## Conclusion

This deployment guide provides comprehensive instructions for deploying the Basalt integration into llauncher. Follow the steps according to your deployment environment and requirements. For production deployments, consider using Docker or systemd for better process management and monitoring.

For additional support, refer to the main documentation and examples provided in the integration package.
