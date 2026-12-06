# Basalt Integration Patterns for llauncher

## Pattern 1: Process Lifecycle Management

### Problem
Basalt runs as a separate subprocess that llauncher must orchestrate, monitor, and control.

### Solution: Supervisor Pattern

```
┌─────────────────────────────────────────────────────────────┐
│                    llauncher Supervisor                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐          │
│  │  Process    │  │  Health     │  │  Metrics    │          │
│  │  Manager    │  │  Monitor    │  │  Collector  │          │
│  └──────┬──────┘  └──────┬──────┘  └──────┬──────┘          │
│         │                │                │                  │
│         └────────────────┴────────────────┘                  │
│                          │                                   │
│                          ▼                                   │
│              ┌─────────────────────┐                        │
│              │   Basalt Process    │                        │
│              │  (basalt serve)     │                        │
│              └─────────────────────┘                        │
└─────────────────────────────────────────────────────────────┘
```

**Implementation:**
```python
class BasaltSupervisor:
    def __init__(self, config: BasaltConfig):
        self.config = config
        self.process: Optional[Process] = None
        self.health_monitor = HealthMonitor()
        self.metrics_collector = MetricsCollector()
        
    def start(self):
        """Start Basalt process with lifecycle management"""
        self.process = Process(
            cmd=['basalt', 'serve', '--config', self.config.path],
            stdout=PIPE,
            stderr=PIPE
        )
        self._wait_for_ready()
        self._start_health_monitoring()
        self._start_metrics_collection()
        
    def _wait_for_ready(self):
        """Wait for READY signal from Basalt"""
        while True:
            line = self.process.stdout.readline().decode()
            if line.startswith('INFO'):
                self._parse_info_line(line)
            elif line.startswith('READY'):
                self._on_ready()
                break
                
    def stop(self):
        """Graceful shutdown with timeout"""
        if self.process:
            self.process.stdin.write('QUIT\n')
            self.process.stdin.flush()
            try:
                self.process.wait(timeout=30)
            except TimeoutExpired:
                self.process.terminate()
                
    def health_check(self) -> HealthStatus:
        """Perform health check and return status"""
        return self.health_monitor.check()
```

**State Machine:**
```
STARTING ──> READY ──> RUNNING ──> STOPPING ──> STOPPED
    │           │         │           │            │
    │           │         │           └─────────────┘
    │           │         └──────────────┘
    │           └──────────────────┘
    └──────────────────────────────────>
```

## Pattern 2: Configuration Management

### Problem
Basalt uses JSON configuration, but llauncher uses YAML profiles. Need bidirectional conversion.

### Solution: Adapter Pattern

```
┌─────────────────────────────────────────────────────────────┐
│                   Configuration Adapters                     │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  llauncher YAML          Basalt JSON                        │
│  ┌─────────────┐        ┌─────────────┐                    │
│  │ profile:    │        │ config:     │                    │
│  │   engine:   │◄──────►│   engine:   │                    │
│  │   basalt    │        │   basalt    │                    │
│  │   params:   │        │   params:   │                    │
│  │   n_ctx:4096│        │   n_ctx:4096│                    │
│  └─────────────┘        └─────────────┘                    │
│         │                       │                           │
│         └───────────┬───────────┘                           │
│                     │                                       │
│            ┌────────▼────────┐                             │
│            │  ConfigAdapter  │                             │
│            │  (bidirectional)│                             │
│            └─────────────────┘                             │
│                     │                                       │
│         ┌───────────┴───────────┐                           │
│         │                       │                           │
│  ┌──────▼──────┐        ┌──────▼──────┐                   │
│  │  Validation │        │ Generation  │                   │
│  │  Layer      │        │  Layer      │                   │
│  └─────────────┘        └─────────────┘                   │
└─────────────────────────────────────────────────────────────┘
```

**Implementation:**
```python
class BasaltConfigAdapter:
    """Convert between llauncher YAML and Basalt JSON configs"""
    
    # Default values for common parameters
    DEFAULTS = {
        'n_ctx': 4096,
        'n_batch': 512,
        'n_gpu_layers': -1,
        'gpu_mode': 'tensor',
        'host': '0.0.0.0',
        'port': 8080,
        'kv_cache_type': 'q4_0'
    }
    
    def to_basalt_config(self, llauncher_config: dict) -> dict:
        """Convert llauncher params to Basalt JSON format"""
        params = llauncher_config.get('params', {})
        
        basalt_config = {
            'engine': {
                'n_gpu_layers': params.get('n_gpu_layers', self.DEFAULTS['n_gpu_layers']),
                'n_ctx': params.get('n_ctx', self.DEFAULTS['n_ctx']),
                'n_batch': params.get('n_batch', self.DEFAULTS['n_batch']),
                'gpu_mode': params.get('gpu_mode', self.DEFAULTS['gpu_mode']),
            },
            'server': {
                'host': params.get('host', self.DEFAULTS['host']),
                'port': params.get('port', self.DEFAULTS['port']),
            },
            'models': [
                {
                    'model': llauncher_config.get('model_path'),
                    'gpu': params.get('gpu_devices', '0'),
                    'kv': params.get('kv_cache_type', self.DEFAULTS['kv_cache_type']),
                }
            ],
        }
        
        return self._validate_config(basalt_config)
    
    def from_basalt_config(self, basalt_config: dict) -> dict:
        """Convert Basalt JSON back to llauncher params"""
        return {
            'engine': 'basalt',
            'model_path': basalt_config['models'][0]['model'],
            'params': {
                'n_ctx': basalt_config['engine']['n_ctx'],
                'n_batch': basalt_config['engine']['n_batch'],
                'n_gpu_layers': basalt_config['engine']['n_gpu_layers'],
                'gpu_mode': basalt_config['engine']['gpu_mode'],
                'host': basalt_config['server']['host'],
                'port': basalt_config['server']['port'],
                'gpu_devices': basalt_config['models'][0]['gpu'],
                'kv_cache_type': basalt_config['models'][0]['kv'],
            }
        }
```

## Pattern 3: Health Monitoring

### Problem
Need to detect when Basalt is ready, healthy, or failing.

### Solution: Observer Pattern

```
┌─────────────────────────────────────────────────────────────┐
│                   Health Monitoring                          │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Basalt Process ────> Stdout Parser ────> State Detector    │
│       │                    │                    │           │
│       │                    │                    ▼           │
│       │                    │            ┌─────────────┐    │
│       │                    │            │   Health    │    │
│       │                    │            │   Status    │    │
│       │                    │            └──────┬──────┘    │
│       │                    │                   │           │
│       ▼                    ▼                   ▼           │
│  ┌─────────┐        ┌─────────┐        ┌─────────────┐   │
│  │  API    │        │  Log    │        │  Alerting   │   │
│  │Endpoint │        │ Parser  │        │  Service    │   │
│  └─────────┘        └─────────┘        └─────────────┘   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

**Implementation:**
```python
class BasaltHealthMonitor:
    """Monitor Basalt health via multiple signals"""
    
    def __init__(self, process: Process, api_endpoint: str):
        self.process = process
        self.api_endpoint = api_endpoint
        self.state = 'UNKNOWN'
        self.last_check = None
        self.health_history = []
        
    def check(self) -> HealthStatus:
        """Comprehensive health check"""
        checks = [
            self._check_process_alive(),
            self._check_api_endpoint(),
            self._check_output_stream(),
            self._check_resource_usage(),
        ]
        
        overall = all(checks)
        self.state = 'HEALTHY' if overall else 'UNHEALTHY'
        self.last_check = time.time()
        
        return HealthStatus(
            healthy=overall,
            state=self.state,
            checks={check.name: check.passed for check in checks},
            timestamp=self.last_check
        )
    
    def _check_process_alive(self) -> CheckResult:
        """Verify Basalt process is running"""
        alive = self.process.poll() is None
        return CheckResult('process_alive', alive)
    
    def _check_api_endpoint(self) -> CheckResult:
        """Check if API endpoint responds"""
        try:
            response = requests.get(f'{self.api_endpoint}/health', timeout=5)
            return CheckResult('api_endpoint', response.status_code == 200)
        except Exception as e:
            return CheckResult('api_endpoint', False, str(e))
    
    def _check_output_stream(self) -> CheckResult:
        """Verify stdout is producing expected output"""
        # Check for READY or recent output
        return CheckResult('output_stream', True)  # Simplified
    
    def _check_resource_usage(self) -> CheckResult:
        """Check VRAM and memory usage"""
        # Query via VRAM command or API
        return CheckResult('resource_usage', True)  # Simplified

class HealthStatus:
    def __init__(self, healthy: bool, state: str, checks: dict, timestamp: float):
        self.healthy = healthy
        self.state = state
        self.checks = checks
        self.timestamp = timestamp
```

## Pattern 4: Model Management

### Problem
Basalt supports multiple model families with different configurations. Need to detect and configure them automatically.

### Solution: Strategy Pattern

```
┌─────────────────────────────────────────────────────────────┐
│                   Model Management                           │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Model File ──> Family Detector ──> Strategy Selector       │
│       │                │                    │               │
│       │                │                    ▼               │
│       │                │            ┌─────────────┐        │
│       │                │            │  Model      │        │
│       │                │            │  Strategy   │        │
│       │                │            └──────┬──────┘        │
│       │                │                   │               │
│       ▼                ▼                   ▼               │
│  ┌─────────┐    ┌─────────┐        ┌─────────────┐        │
│  │  GGUF   │    │ Qwen    │        │  Config     │        │
│  │ Parser  │    │ Strategy│        │  Generator  │        │
│  └─────────┘    └─────────┘        └─────────────┘        │
│       │                │                    │               │
│       ▼                ▼                    ▼               │
│  ┌─────────┐    ┌─────────┐        ┌─────────────┐        │
│  │Metadata │    │DeepSeek │        │  Basalt     │        │
│  │Extract  │    │Strategy │        │  Config     │        │
│  └─────────┘    └─────────┘        └─────────────┘        │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

**Implementation:**
```python
class ModelFamilyStrategy(ABC):
    """Base strategy for model family configuration"""
    
    @abstractmethod
    def detect(self, model_path: str) -> bool:
        """Detect if this strategy matches the model"""
        pass
    
    @abstractmethod
    def get_config(self, model_path: str) -> dict:
        """Generate Basalt config for this model family"""
        pass
    
    @abstractmethod
    def get_defaults(self) -> dict:
        """Get default parameters for this family"""
        pass

class QwenStrategy(ModelFamilyStrategy):
    def detect(self, model_path: str) -> bool:
        return 'qwen' in model_path.lower()
    
    def get_config(self, model_path: str) -> dict:
        return {
            'engine': {
                'n_ctx': 4096,
                'n_batch': 512,
                'n_gpu_layers': -1,
                'gpu_mode': 'tensor'
            },
            'models': [{'model': model_path, 'gpu': '0'}]
        }

class DeepSeekStrategy(ModelFamilyStrategy):
    def detect(self, model_path: str) -> bool:
        return 'deepseek' in model_path.lower()
    
    def get_config(self, model_path: str) -> dict:
        return {
            'engine': {
                'n_ctx': 8192,
                'n_batch': 1024,
                'n_gpu_layers': -1,
                'gpu_mode': 'tensor'
            },
            'models': [{'model': model_path, 'gpu': '0'}]
        }

class ModelFamilyDetector:
    def __init__(self):
        self.strategies = [
            QwenStrategy(),
            DeepSeekStrategy(),
            GemmaStrategy(),
            GLMStrategy(),
        ]
    
    def detect(self, model_path: str) -> ModelFamilyStrategy:
        for strategy in self.strategies:
            if strategy.detect(model_path):
                return strategy
        return DefaultStrategy()
```

## Pattern 5: Metrics Collection

### Problem
Need to collect and expose Basalt metrics in a format llauncher can consume.

### Solution: Decorator Pattern

```
┌─────────────────────────────────────────────────────────────┐
│                   Metrics Collection                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Basalt Process ──> Metrics Decorator ──> Metrics Store    │
│       │                    │                    │           │
│       │                    │                    ▼           │
│       │                    │            ┌─────────────┐    │
│       │                    │            │  Prometheus │    │
│       │                    │            │  Endpoint   │    │
│       │                    │            └─────────────┘    │
│       ▼                    ▼                    │           │
│  ┌─────────┐        ┌─────────┐            │           │
│  │  Token  │        │  Latency│            ▼           │
│  │ Counter │        │ Timer   │      ┌─────────────┐   │
│  └─────────┘        └─────────┘      │  Dashboard  │   │
│       │                │             └─────────────┘   │
│       ▼                ▼                              │
│  ┌─────────┐    ┌─────────┐                        │
│  │  Queue  │    │  Error  │                        │
│  │ Depth   │    │ Rate    │                        │
│  └─────────┘    └─────────┘                        │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

**Implementation:**
```python
class MetricsCollector:
    """Collect metrics from Basalt process"""
    
    def __init__(self):
        self.token_counter = 0
        self.request_count = 0
        self.latency_samples = []
        self.error_count = 0
        
    def collect_from_output(self, line: str):
        """Parse Basalt output for metrics"""
        if line.startswith('DONE'):
            self._parse_done_line(line)
        elif line.startswith('ERROR'):
            self._parse_error_line(line)
        elif line.startswith('PP'):
            self._parse_progress_line(line)
    
    def _parse_done_line(self, line: str):
        """Extract tokens and timing from DONE line"""
        # DONE <tokens> <time_ms> <finish_reason>
        parts = line.split()
        if len(parts) >= 3:
            tokens = int(parts[1])
            time_ms = int(parts[2])
            self.token_counter += tokens
            self.latency_samples.append(time_ms)
    
    def get_metrics(self) -> dict:
        """Return metrics in Prometheus format"""
        avg_latency = sum(self.latency_samples) / len(self.latency_samples) if self.latency_samples else 0
        
        return {
            'basalt_tokens_total': self.token_counter,
            'basalt_requests_total': self.request_count,
            'basalt_latency_ms_avg': avg_latency,
            'basalt_errors_total': self.error_count,
        }
    
    def expose_prometheus(self) -> str:
        """Expose metrics in Prometheus text format"""
        metrics = self.get_metrics()
        lines = []
        for name, value in metrics.items():
            lines.append(f'# TYPE {name} gauge')
            lines.append(f'{name} {value}')
        return '\n'.join(lines)
```

## Pattern 6: Error Handling and Recovery

### Problem
Basalt processes can fail in various ways. Need robust error handling and recovery.

### Solution: Circuit Breaker Pattern

```
┌─────────────────────────────────────────────────────────────┐
│                   Error Handling                             │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Request ──> Circuit Breaker ──> Basalt Process            │
│       │            │                   │                    │
│       │            │                   ▼                    │
│       │            │            ┌─────────────┐            │
│       │            │            │   Success   │            │
│       │            │            └──────┬──────┘            │
│       │            │                   │                    │
│       │            │                   ▼                    │
│       │            │            ┌─────────────┐            │
│       │            │            │   Failure   │            │
│       │            │            └──────┬──────┘            │
│       │            │                   │                    │
│       ▼            ▼                   ▼                    │
│  ┌─────────┐  ┌─────────┐        ┌─────────────┐          │
│  │ Retry   │  │ Fallback│        │  Recovery   │          │
│  │ Logic   │  │ Handler │        │  Actions    │          │
│  └─────────┘  └─────────┘        └─────────────┘          │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

**Implementation:**
```python
class CircuitBreaker:
    """Implement circuit breaker pattern for Basalt process"""
    
    def __init__(self, failure_threshold: int = 3, timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = 'CLOSED'  # CLOSED, OPEN, HALF_OPEN
    
    def call(self, func, *args, **kwargs):
        """Execute function with circuit breaker protection"""
        if self.state == 'OPEN':
            if self._should_attempt_reset():
                self.state = 'HALF_OPEN'
            else:
                raise CircuitBreakerOpenError()
        
        try:
            result = func(*args, **kwargs)
            self._on_success()
            return result
        except Exception as e:
            self._on_failure()
            raise e
    
    def _on_success(self):
        """Reset failure count on success"""
        self.failure_count = 0
        self.state = 'CLOSED'
    
    def _on_failure(self):
        """Increment failure count and open circuit if threshold reached"""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = 'OPEN'
    
    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt reset"""
        if self.last_failure_time is None:
            return True
        return time.time() - self.last_failure_time >= self.timeout

class BasaltErrorHandler:
    """Handle Basalt-specific errors with recovery strategies"""
    
    def __init__(self, supervisor):
        self.supervisor = supervisor
        self.circuit_breaker = CircuitBreaker()
    
    def handle_error(self, error_type: str, error_data: dict):
        """Handle specific Basalt errors"""
        handlers = {
            'context_overflow': self._handle_context_overflow,
            'oom': self._handle_oom,
            'timeout': self._handle_timeout,
            'process_crash': self._handle_process_crash,
        }
        
        handler = handlers.get(error_type, self._handle_generic)
        return handler(error_data)
    
    def _handle_context_overflow(self, error_data: dict):
        """Handle context overflow by reducing context size"""
        current_ctx = error_data.get('current_context', 4096)
        new_ctx = max(1024, current_ctx // 2)
        
        return {
            'action': 'reduce_context',
            'new_context': new_ctx,
            'message': f'Reduced context from {current_ctx} to {new_ctx}'
        }
    
    def _handle_oom(self, error_data: dict):
        """Handle OOM by reducing batch size or GPU layers"""
        return {
            'action': 'reduce_memory',
            'new_batch': error_data.get('current_batch', 512) // 2,
            'new_gpu_layers': max(1, error_data.get('current_layers', -1) - 1),
            'message': 'Reduced batch size and GPU layers'
        }
```

## Integration Points Summary

| Component | Pattern | Description |
|-----------|---------|-------------|
| Process Management | Supervisor | Lifecycle management with health monitoring |
| Configuration | Adapter | Bidirectional conversion between formats |
| Health Monitoring | Observer | Multi-signal health detection |
| Model Management | Strategy | Family-specific configuration strategies |
| Metrics | Decorator | Non-intrusive metrics collection |
| Error Handling | Circuit Breaker | Resilient error handling and recovery |

## Implementation Order

1. **Process Supervisor** - Foundation for all other patterns
2. **Config Adapter** - Enable configuration management
3. **Health Monitor** - Enable status detection
4. **Error Handler** - Enable resilience
5. **Metrics Collector** - Enable observability
6. **Model Detector** - Enable automatic configuration

---

*Patterns designed: 2026-12-06*
*Based on Basalt v0.7.0 architecture*
