# Basalt Integration for llauncher

This package provides a comprehensive integration layer between llauncher and Basalt, implementing robust patterns for process management, configuration handling, health monitoring, and metrics collection.

## Overview

The integration follows six key patterns:

1. **Process Lifecycle Management** - State machine for process control
2. **Configuration Management** - Bidirectional conversion between llauncher YAML and Basalt JSON
3. **Health Monitoring** - Multi-signal health detection
4. **Model Management** - Strategy pattern for different model families
5. **Metrics Collection** - Non-intrusive metrics gathering
6. **Error Handling** - Circuit breaker pattern for resilience

## Quick Start

### Basic Usage

```python
from basalt_integration import quick_start

# Start Basalt with automatic configuration detection
manager = quick_start(
    "models/Qwen3.8-Flash-Next-GGUF/model.gguf",
    n_ctx=8192,
    port=9000
)

# The manager is now running Basalt
# Perform operations...

# Shutdown when done
manager.shutdown()
```

### Manual Configuration

```python
from basalt_integration import BasaltManager, BasaltConfig, ModelConfig, EngineConfig, ServerConfig

# Create custom configuration
config = BasaltConfig(
    version=2,
    models=[
        ModelConfig(
            model_path="models/Qwen3.8-Flash-Next-GGUF/model.gguf",
            gpu="0",
            kv="q4_0"
        )
    ],
    engine=EngineConfig(
        n_ctx=16384,
        n_batch=1024,
        n_gpu_layers=-1,
        gpu_mode="tensor"
    ),
    server=ServerConfig(
        host="0.0.0.0",
        port=8080
    )
)

# Create manager with custom config
manager = BasaltManager()
manager.initialize()
manager.update_config(config)
manager.start()

# ... perform operations ...

manager.shutdown()
```

## Core Components

### BasaltManager

The main manager class that orchestrates the entire integration:

```python
from basalt_integration import BasaltManager

manager = BasaltManager()

# Initialize with default configuration
config = manager.initialize()

# Or initialize from file
config = manager.initialize("config.json")

# Start the process
manager.start()

# Check health
health = manager.get_health()
print(f"Healthy: {health.healthy}")

# Get metrics
metrics = manager.get_metrics()
print(f"Tokens: {metrics.tokens_total}")

# Shutdown
manager.shutdown()
```

### Configuration Classes

#### BasaltConfig
Complete configuration container:

```python
config = BasaltConfig(
    version=2,
    models=[...],
    engine=EngineConfig(...),
    server=ServerConfig(...)
)

# Convert to JSON
json_str = config.to_json()

# Convert to dictionary
config_dict = config.to_dict()

# Create from dictionary
config = BasaltConfig.from_dict(data)

# Create from JSON string
config = BasaltConfig.from_json(json_str)

# Create from file
config = BasaltConfig.from_file("config.json")
```

#### ModelConfig
Model-specific configuration:

```python
model_config = ModelConfig(
    model_path="models/Qwen3.8-Flash-Next-GGUF/model.gguf",
    gpu="0",
    kv="q4_0"
)
```

#### EngineConfig
Engine parameters:

```python
engine_config = EngineConfig(
    n_ctx=4096,        # Context length
    n_batch=512,       # Batch size
    n_gpu_layers=-1,   # GPU layers (-1 for all)
    gpu_mode="tensor"  # GPU mode
)
```

#### ServerConfig
Server settings:

```python
server_config = ServerConfig(
    host="0.0.0.0",    # Host address
    port=8080          # Port number
)
```

### Model Family Strategies

Automatic configuration based on model family:

```python
from basalt_integration import ModelFamilyDetector

detector = ModelFamilyDetector()

# Get configuration for different model families
qwen_config = detector.get_config("models/Qwen3.8-Flash-Next/model.gguf")
deepseek_config = detector.get_config("models/DeepSeek-V4.1-Flash/model.gguf")
gemma_config = detector.get_config("models/Gemma-4/model.gguf")
glm_config = detector.get_config("models/GLM-5.3-Flash/model.gguf")
```

Supported model families:
- **Qwen**: Qwen3.8-Flash-Next, Qwen3.8-27B
- **DeepSeek**: DeepSeek-V4.1-Flash
- **Gemma**: Gemma 4
- **GLM**: GLM-5.3-Flash
- **Default**: Fallback for unknown models

### Health Monitoring

Comprehensive health checking:

```python
from basalt_integration import HealthMonitor

monitor = HealthMonitor(process, api_endpoint="http://localhost:8080")

# Perform health check
status = monitor.check()

print(f"Overall healthy: {status.healthy}")
print(f"State: {status.state}")
print(f"Individual checks: {status.checks}")

# Get health history
history = monitor.get_health_history(limit=10)
```

Health checks include:
- Process alive check
- API endpoint responsiveness
- Output stream validation
- Resource usage monitoring

### Metrics Collection

Non-intrusive metrics gathering:

```python
from basalt_integration import MetricsCollector

collector = MetricsCollector()

# Collect metrics from output
collector.collect_from_output("DONE 100 500")
collector.collect_from_output("ERROR: Some error")

# Get metrics
metrics = collector.get_metrics()
print(f"Tokens: {metrics.tokens_total}")
print(f"Requests: {metrics.requests_total}")
print(f"Avg latency: {metrics.latency_ms_avg}")
print(f"Errors: {metrics.errors_total}")

# Export in Prometheus format
prometheus_output = metrics.to_prometheus()
print(prometheus_output)
```

### Circuit Breaker Pattern

Resilient error handling:

```python
from basalt_integration import CircuitBreaker

breaker = CircuitBreaker(failure_threshold=3, timeout=60)

def risky_operation():
    # Your operation here
    return "success"

# Use circuit breaker protection
try:
    result = breaker.call(risky_operation)
    print(f"Success: {result}")
except Exception as e:
    print(f"Failed: {e}")

# Check circuit breaker state
print(f"State: {breaker.state}")
print(f"Failures: {breaker.failure_count}")
```

## Configuration Examples

### Multiple Models Configuration

```python
config = BasaltConfig(
    version=2,
    models=[
        ModelConfig(
            model_path="models/Qwen3.8-Flash-Next-GGUF/model.gguf",
            gpu="0"
        ),
        ModelConfig(
            model_path="models/DeepSeek-V4.1-Flash/model.gguf",
            gpu="1"
        ),
        ModelConfig(
            model_path="models/Gemma-4/model.gguf",
            gpu="0,1"
        )
    ],
    engine=EngineConfig(n_ctx=8192),
    server=ServerConfig(port=8080)
)
```

### Custom Engine Settings

```python
engine_config = EngineConfig(
    n_ctx=32768,        # Large context for long documents
    n_batch=2048,       # Large batch size for throughput
    n_gpu_layers=2,     # Use 2 GPU layers
    gpu_mode="pipeline" # Pipeline mode for better performance
)
```

### Custom Server Settings

```python
server_config = ServerConfig(
    host="127.0.0.1",   # Localhost only
    port=9000           # Custom port
)
```

## Process States

The integration uses a state machine for process lifecycle:

```python
from basalt_integration import BasaltState

states = [
    BasaltState.UNINITIALIZED,  # Initial state
    BasaltState.INITIALIZED,    # Configuration loaded
    BasaltState.STARTING,       # Process starting
    BasaltState.READY,          # Ready to accept requests
    BasaltState.RUNNING,        # Actively processing
    BasaltState.STOPPING,       # Graceful shutdown
    BasaltState.STOPPED,        # Process stopped
    BasaltState.ERROR,          # Error state
    BasaltState.RESTARTING      # Restarting
]
```

## Health Check Structure

```python
from basalt_integration import HealthStatus, HealthCheck

# Individual health check
check = HealthCheck(
    name="process_alive",
    passed=True,
    message="Process is running"
)

# Comprehensive health status
status = HealthStatus(
    healthy=True,
    state=BasaltState.RUNNING,
    checks={
        "process_alive": True,
        "api_endpoint": True,
        "output_stream": True,
        "resource_usage": True
    },
    message="All checks passed"
)
```

## Metrics Structure

```python
from basalt_integration import Metrics

metrics = Metrics(
    tokens_total=1000,
    requests_total=50,
    latency_ms_avg=250.5,
    errors_total=2,
    uptime_seconds=3600.0,
    tokens_per_second=0.28
)

# Convert to dictionary
metrics_dict = metrics.to_dict()

# Export in Prometheus format
prometheus_text = metrics.to_prometheus()
```

## Integration Patterns

### 1. Process Lifecycle Management

```python
# State transitions
manager.state = BasaltState.STARTING
# ... startup logic ...
manager.state = BasaltState.READY
# ... ready logic ...
manager.state = BasaltState.RUNNING
# ... running logic ...
manager.state = BasaltState.STOPPING
# ... shutdown logic ...
manager.state = BasaltState.STOPPED
```

### 2. Configuration Management

```python
# Convert from llauncher YAML
llauncher_params = {
    "n_ctx": 4096,
    "n_batch": 512,
    "n_gpu_layers": -1,
    "gpu_mode": "tensor"
}

# Convert to Basalt JSON
config = BasaltConfig(
    engine=EngineConfig(**llauncher_params),
    # ... other config ...
)

basalt_json = config.to_json()
```

### 3. Health Monitoring

```python
# Multi-signal health detection
monitor = HealthMonitor(process, api_endpoint)

# Check all signals
status = monitor.check()

# Track health over time
history = monitor.get_health_history()
```

### 4. Model Management

```python
# Strategy pattern for model families
detector = ModelFamilyDetector()

# Automatic detection and configuration
for model_path in model_paths:
    config = detector.get_config(model_path)
    # Use config for this model
```

### 5. Metrics Collection

```python
# Non-intrusive metrics gathering
collector = MetricsCollector()

# Parse Basalt output
for line in output_lines:
    collector.collect_from_output(line)

# Get aggregated metrics
metrics = collector.get_metrics()
```

### 6. Error Handling

```python
# Circuit breaker pattern
breaker = CircuitBreaker(failure_threshold=3, timeout=60)

# Protect operations
try:
    result = breaker.call(operation)
except CircuitBreakerOpenError:
    # Handle open circuit
    pass
```

## Best Practices

### 1. Configuration Management

- Use `create_config()` for automatic configuration detection
- Validate configurations before starting processes
- Save configurations for reproducibility
- Use version 2 format for compatibility

### 2. Health Monitoring

- Monitor multiple health signals
- Track health history for trends
- Set up alerting for unhealthy states
- Regular health checks during operation

### 3. Error Handling

- Use circuit breaker for resilience
- Implement graceful degradation
- Log errors with context
- Monitor error rates

### 4. Metrics Collection

- Collect metrics continuously
- Export in Prometheus format
- Monitor key metrics (tokens, latency, errors)
- Set up alerting for anomalies

### 5. Process Management

- Use state machine for lifecycle
- Implement graceful shutdown
- Handle restarts gracefully
- Monitor process health

## Testing

Run the test suite:

```bash
python -m pytest basalt_integration_test.py -v
```

Or run tests directly:

```bash
python basalt_integration_test.py
```

## Examples

Run the example script:

```bash
python basalt_examples.py
```

The examples demonstrate:
- Basic usage
- Custom configuration
- Model family detection
- Multiple models
- Configuration management
- Health and metrics
- Circuit breaker pattern

## Integration with llauncher

### Configuration Template

```yaml
# llauncher configuration
version: 2
models:
  - model: "models/Qwen3.8-Flash-Next-GGUF/model.gguf"
    gpu: "0"
    kv: "q4_0"
engine:
  n_ctx: 4096
  n_batch: 512
  n_gpu_layers: -1
  gpu_mode: "tensor"
server:
  host: "0.0.0.0"
  port: 8080
```

### Launch Command

```yaml
# llauncher launch command
launch_cmd: "basalt serve --config {config_file}"
launch_cmd_finish: "basalt stop --config {config_file}"
```

### Parameters Mapping

```yaml
# llauncher parameters
params:
  engine:
    n_gpu_layers: "{n_gpu_layers}"
    n_ctx: "{n_ctx}"
    n_batch: "{n_batch}"
    gpu_mode: "{gpu_mode}"
  server:
    host: "{host}"
    port: "{port}"
  models:
    - model: "{model_path}"
      gpu: "{gpu_devices}"
      kv: "{kv_cache_type}"
```

## Troubleshooting

### Common Issues

1. **Process won't start**
   - Check configuration file syntax
   - Verify model paths exist
   - Check port availability
   - Review Basalt logs

2. **Health checks failing**
   - Verify process is running
   - Check API endpoint responsiveness
   - Monitor resource usage
   - Review error logs

3. **Configuration issues**
   - Validate JSON/YAML syntax
   - Check parameter ranges
   - Verify model compatibility
   - Review configuration examples

### Debug Mode

Enable debug logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### Health Check Debugging

```python
# Get detailed health information
status = manager.get_health()
print(f"Overall: {status.healthy}")
print(f"Checks: {status.checks}")
print(f"Message: {status.message}")
```

## Performance Tuning

### Context Length (n_ctx)

- Larger contexts (8192+) for long documents
- Smaller contexts (2048-4096) for faster processing
- Balance memory usage vs. capability

### Batch Size (n_batch)

- Larger batches (1024+) for throughput
- Smaller batches (256-512) for responsiveness
- Consider GPU memory constraints

### GPU Layers (n_gpu_layers)

- -1 for all layers (maximum performance)
- Positive numbers for specific layer counts
- Consider GPU memory limitations

## Monitoring

### Key Metrics

- **tokens_total**: Total tokens processed
- **requests_total**: Total requests handled
- **latency_ms_avg**: Average response time
- **errors_total**: Error count
- **tokens_per_second**: Throughput rate

### Health Signals

- **process_alive**: Process running status
- **api_endpoint**: API responsiveness
- **output_stream**: Output validation
- **resource_usage**: Memory/GPU usage

## Support

For issues and questions:

1. Check the troubleshooting section
2. Review the examples
3. Run the test suite
4. Check Basalt documentation
5. Review integration patterns

## License

This integration follows the same license as llauncher and Basalt.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Update documentation
5. Submit a pull request

---

**Version**: 1.0.0  
**Last Updated**: December 2024  
**Compatible with**: Basalt v0.7.0, llauncher
