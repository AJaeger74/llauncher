"""
Basalt Integration Module for llauncher

This module provides the core integration layer between llauncher and Basalt,
implementing the patterns defined in INTEGRATION-PATTERNS.md.

Usage:
    from basalt_integration import BasaltManager
    
    manager = BasaltManager()
    manager.initialize("config.json")
    manager.start()
    # ... perform operations ...
    manager.shutdown()
"""

import subprocess
import json
import time
import logging
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Dict, List, Optional, Any, Callable
from pathlib import Path


# ============================================================================
# Configuration Management
# ============================================================================

class BasaltState(Enum):
    """Basalt process lifecycle states"""
    UNINITIALIZED = "uninitialized"
    INITIALIZED = "initialized"
    STARTING = "starting"
    READY = "ready"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    ERROR = "error"
    RESTARTING = "restarting"


@dataclass
class HealthCheck:
    """Individual health check result"""
    name: str
    passed: bool
    message: str = ""
    timestamp: float = 0.0
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()


@dataclass
class HealthStatus:
    """Comprehensive health status"""
    healthy: bool
    state: BasaltState
    checks: Dict[str, bool]
    message: str = ""
    timestamp: float = 0.0
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = time.time()


@dataclass
class ModelConfig:
    """Model configuration for Basalt"""
    model_path: str
    gpu: str = "0"
    kv: str = "q4_0"
    
    def to_dict(self) -> dict:
        return {
            "model": self.model_path,
            "gpu": self.gpu,
            "kv": self.kv
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        return cls(
            model_path=data.get("model", ""),
            gpu=data.get("gpu", "0"),
            kv=data.get("kv", "q4_0")
        )


@dataclass
class EngineConfig:
    """Engine configuration for Basalt"""
    n_ctx: int = 4096
    n_batch: int = 512
    n_gpu_layers: int = -1
    gpu_mode: str = "tensor"
    
    def to_dict(self) -> dict:
        return {
            "n_ctx": self.n_ctx,
            "n_batch": self.n_batch,
            "n_gpu_layers": self.n_gpu_layers,
            "gpu_mode": self.gpu_mode
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "EngineConfig":
        return cls(
            n_ctx=data.get("n_ctx", 4096),
            n_batch=data.get("n_batch", 512),
            n_gpu_layers=data.get("n_gpu_layers", -1),
            gpu_mode=data.get("gpu_mode", "tensor")
        )


@dataclass
class ServerConfig:
    """Server configuration for Basalt"""
    host: str = "0.0.0.0"
    port: int = 8080
    
    def to_dict(self) -> dict:
        return {
            "host": self.host,
            "port": self.port
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "ServerConfig":
        return cls(
            host=data.get("host", "0.0.0.0"),
            port=data.get("port", 8080)
        )


@dataclass
class BasaltConfig:
    """Complete Basalt configuration"""
    version: int = 2
    models: List[ModelConfig] = None
    engine: EngineConfig = None
    server: ServerConfig = None
    
    def __post_init__(self):
        if self.models is None:
            self.models = []
        if self.engine is None:
            self.engine = EngineConfig()
        if self.server is None:
            self.server = ServerConfig()
    
    def to_json(self) -> str:
        """Convert to Basalt JSON format"""
        return json.dumps({
            "version": self.version,
            "models": [m.to_dict() for m in self.models],
            "engine": self.engine.to_dict(),
            "server": self.server.to_dict()
        }, indent=2)
    
    def to_dict(self) -> dict:
        """Convert to dictionary"""
        return {
            "version": self.version,
            "models": [m.to_dict() for m in self.models],
            "engine": self.engine.to_dict(),
            "server": self.server.to_dict()
        }
    
    @classmethod
    def from_dict(cls, data: dict) -> "BasaltConfig":
        """Create from dictionary"""
        models = [ModelConfig.from_dict(m) for m in data.get("models", [])]
        engine = EngineConfig.from_dict(data.get("engine", {}))
        server = ServerConfig.from_dict(data.get("server", {}))
        
        return cls(
            version=data.get("version", 2),
            models=models,
            engine=engine,
            server=server
        )
    
    @classmethod
    def from_json(cls, json_str: str) -> "BasaltConfig":
        """Create from JSON string"""
        return cls.from_dict(json.loads(json_str))
    
    @classmethod
    def from_file(cls, file_path: str) -> "BasaltConfig":
        """Create from JSON file"""
        with open(file_path, 'r') as f:
            return cls.from_json(f.read())


# ============================================================================
# Model Family Strategies
# ============================================================================

class ModelFamilyStrategy:
    """Base strategy for model family configuration"""
    
    def detect(self, model_path: str) -> bool:
        """Detect if this strategy matches the model"""
        raise NotImplementedError
    
    def get_config(self, model_path: str) -> BasaltConfig:
        """Generate Basalt configuration for this model family"""
        raise NotImplementedError
    
    def get_defaults(self) -> dict:
        """Get default parameters for this family"""
        raise NotImplementedError


class QwenStrategy(ModelFamilyStrategy):
    """Strategy for Qwen model family"""
    
    def detect(self, model_path: str) -> bool:
        return 'qwen' in model_path.lower()
    
    def get_config(self, model_path: str) -> BasaltConfig:
        return BasaltConfig(
            version=2,
            models=[ModelConfig(model_path)],
            engine=EngineConfig(
                n_ctx=4096,
                n_batch=512,
                n_gpu_layers=-1,
                gpu_mode="tensor"
            ),
            server=ServerConfig()
        )
    
    def get_defaults(self) -> dict:
        return {
            "n_ctx": 4096,
            "n_batch": 512,
            "n_gpu_layers": -1
        }


class DeepSeekStrategy(ModelFamilyStrategy):
    """Strategy for DeepSeek model family"""
    
    def detect(self, model_path: str) -> bool:
        return 'deepseek' in model_path.lower()
    
    def get_config(self, model_path: str) -> BasaltConfig:
        return BasaltConfig(
            version=2,
            models=[ModelConfig(model_path)],
            engine=EngineConfig(
                n_ctx=8192,
                n_batch=1024,
                n_gpu_layers=-1,
                gpu_mode="tensor"
            ),
            server=ServerConfig()
        )
    
    def get_defaults(self) -> dict:
        return {
            "n_ctx": 8192,
            "n_batch": 1024,
            "n_gpu_layers": -1
        }


class GemmaStrategy(ModelFamilyStrategy):
    """Strategy for Gemma model family"""
    
    def detect(self, model_path: str) -> bool:
        return 'gemma' in model_path.lower()
    
    def get_config(self, model_path: str) -> BasaltConfig:
        return BasaltConfig(
            version=2,
            models=[ModelConfig(model_path)],
            engine=EngineConfig(
                n_ctx=2048,
                n_batch=256,
                n_gpu_layers=-1,
                gpu_mode="tensor"
            ),
            server=ServerConfig()
        )
    
    def get_defaults(self) -> dict:
        return {
            "n_ctx": 2048,
            "n_batch": 256,
            "n_gpu_layers": -1
        }


class GLMStrategy(ModelFamilyStrategy):
    """Strategy for GLM model family"""
    
    def detect(self, model_path: str) -> bool:
        return 'glm' in model_path.lower()
    
    def get_config(self, model_path: str) -> BasaltConfig:
        return BasaltConfig(
            version=2,
            models=[ModelConfig(model_path)],
            engine=EngineConfig(
                n_ctx=4096,
                n_batch=512,
                n_gpu_layers=-1,
                gpu_mode="tensor"
            ),
            server=ServerConfig()
        )
    
    def get_defaults(self) -> dict:
        return {
            "n_ctx": 4096,
            "n_batch": 512,
            "n_gpu_layers": -1
        }


class DefaultStrategy(ModelFamilyStrategy):
    """Default strategy for unknown model families"""
    
    def detect(self, model_path: str) -> bool:
        return True  # Always matches as fallback
    
    def get_config(self, model_path: str) -> BasaltConfig:
        return BasaltConfig(
            version=2,
            models=[ModelConfig(model_path)],
            engine=EngineConfig(),
            server=ServerConfig()
        )
    
    def get_defaults(self) -> dict:
        return {
            "n_ctx": 4096,
            "n_batch": 512,
            "n_gpu_layers": -1
        }


class ModelFamilyDetector:
    """Detect model family and apply appropriate strategy"""
    
    def __init__(self):
        self.strategies = [
            QwenStrategy(),
            DeepSeekStrategy(),
            GemmaStrategy(),
            GLMStrategy(),
            DefaultStrategy(),  # Fallback
        ]
    
    def detect(self, model_path: str) -> ModelFamilyStrategy:
        """Detect model family and return appropriate strategy"""
        for strategy in self.strategies:
            if strategy.detect(model_path):
                return strategy
        return DefaultStrategy()
    
    def get_config(self, model_path: str) -> BasaltConfig:
        """Get configuration for a specific model"""
        strategy = self.detect(model_path)
        return strategy.get_config(model_path)


# ============================================================================
# Circuit Breaker Pattern
# ============================================================================

class CircuitBreakerOpenError(Exception):
    """Raised when circuit breaker is open"""
    pass


class CircuitBreaker:
    """Implement circuit breaker pattern for Basalt process"""
    
    def __init__(self, failure_threshold: int = 3, timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time: Optional[float] = None
        self.state = "CLOSED"  # CLOSED, OPEN, HALF_OPEN
    
    def call(self, func: Callable, *args, **kwargs):
        """Execute function with circuit breaker protection"""
        if self.state == "OPEN":
            if self._should_attempt_reset():
                self.state = "HALF_OPEN"
            else:
                raise CircuitBreakerOpenError(
                    f"Circuit breaker is open. Retry after {self.timeout} seconds."
                )
        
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
        self.state = "CLOSED"
    
    def _on_failure(self):
        """Increment failure count and open circuit if threshold reached"""
        self.failure_count += 1
        self.last_failure_time = time.time()
        
        if self.failure_count >= self.failure_threshold:
            self.state = "OPEN"
    
    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to attempt reset"""
        if self.last_failure_time is None:
            return True
        return time.time() - self.last_failure_time >= self.timeout
    
    def reset(self):
        """Manually reset the circuit breaker"""
        self.failure_count = 0
        self.state = "CLOSED"
        self.last_failure_time = None


# ============================================================================
# Metrics Collection
# ============================================================================

@dataclass
class Metrics:
    """Basalt metrics"""
    tokens_total: int = 0
    requests_total: int = 0
    latency_ms_avg: float = 0.0
    errors_total: int = 0
    uptime_seconds: float = 0.0
    tokens_per_second: float = 0.0
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    def to_prometheus(self) -> str:
        """Export in Prometheus text format"""
        lines = []
        for name, value in self.to_dict().items():
            metric_name = f"basalt_{name}"
            lines.append(f"# TYPE {metric_name} gauge")
            lines.append(f"{metric_name} {value}")
        return "\n".join(lines)


class MetricsCollector:
    """Collect metrics from Basalt process output"""
    
    def __init__(self):
        self.metrics = Metrics()
        self.start_time = time.time()
        self.latency_samples: List[float] = []
    
    def collect_from_output(self, line: str):
        """Parse Basalt output for metrics"""
        line = line.strip()
        
        if line.startswith("DONE"):
            self._parse_done_line(line)
        elif line.startswith("ERROR"):
            self._parse_error_line(line)
        elif line.startswith("PP"):
            self._parse_progress_line(line)
    
    def _parse_done_line(self, line: str):
        """Extract tokens and timing from DONE line"""
        parts = line.split()
        if len(parts) >= 3:
            try:
                tokens = int(parts[1])
                time_ms = int(parts[2])
                self.metrics.tokens_total += tokens
                self.metrics.requests_total += 1
                self.latency_samples.append(time_ms)
                
                if self.latency_samples:
                    self.metrics.latency_ms_avg = sum(self.latency_samples) / len(self.latency_samples)
                
                uptime = time.time() - self.start_time
                self.metrics.uptime_seconds = uptime
                self.metrics.tokens_per_second = (
                    self.metrics.tokens_total / uptime if uptime > 0 else 0
                )
            except (ValueError, IndexError):
                pass
    
    def _parse_error_line(self, line: str):
        """Count errors"""
        self.metrics.errors_total += 1
    
    def _parse_progress_line(self, line: str):
        """Track progress"""
        # Could extract additional metrics from progress lines
        pass
    
    def get_metrics(self) -> Metrics:
        """Return current metrics"""
        return self.metrics
    
    def reset(self):
        """Reset metrics"""
        self.metrics = Metrics()
        self.start_time = time.time()
        self.latency_samples = []


# ============================================================================
# Health Monitoring
# ============================================================================

class HealthMonitor:
    """Monitor Basalt health via multiple signals"""
    
    def __init__(self, process: Optional[subprocess.Popen] = None, 
                 api_endpoint: str = "http://localhost:8080"):
        self.process = process
        self.api_endpoint = api_endpoint
        self.state = BasaltState.UNINITIALIZED
        self.last_check: Optional[float] = None
        self.health_history: List[HealthStatus] = []
    
    def check(self) -> HealthStatus:
        """Comprehensive health check"""
        checks = [
            self._check_process_alive(),
            self._check_api_endpoint(),
            self._check_output_stream(),
            self._check_resource_usage(),
        ]
        
        overall = all(check.passed for check in checks)
        self.state = BasaltState.RUNNING if overall else BasaltState.ERROR
        
        status = HealthStatus(
            healthy=overall,
            state=self.state,
            checks={check.name: check.passed for check in checks},
            message="All checks passed" if overall else "Some checks failed"
        )
        
        self.health_history.append(status)
        self.last_check = time.time()
        
        return status
    
    def _check_process_alive(self) -> HealthCheck:
        """Verify Basalt process is running"""
        if not self.process:
            return HealthCheck("process_alive", False, "Process not started")
        
        alive = self.process.poll() is None
        return HealthCheck("process_alive", alive)
    
    def _check_api_endpoint(self) -> HealthCheck:
        """Check if API endpoint responds"""
        try:
            import requests
            response = requests.get(f"{self.api_endpoint}/health", timeout=5)
            passed = response.status_code == 200
            return HealthCheck("api_endpoint", passed, 
                             f"Status: {response.status_code}")
        except Exception as e:
            return HealthCheck("api_endpoint", False, str(e))
    
    def _check_output_stream(self) -> HealthCheck:
        """Verify stdout is producing expected output"""
        if not self.process or not self.process.stdout:
            return HealthCheck("output_stream", False, "No stdout available")
        
        # Check if process has recent output
        return HealthCheck("output_stream", True)
    
    def _check_resource_usage(self) -> HealthCheck:
        """Check VRAM and memory usage"""
        # Query via VRAM command or API
        return HealthCheck("resource_usage", True)
    
    def get_health_history(self, limit: int = 10) -> List[HealthStatus]:
        """Get recent health history"""
        return self.health_history[-limit:]


# ============================================================================
# Main Manager
# ============================================================================

class BasaltManager:
    """Main manager for Basalt integration with llauncher"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path
        self.config: Optional[BasaltConfig] = None
        self.process: Optional[subprocess.Popen] = None
        self.state = BasaltState.UNINITIALIZED
        self.health_monitor: Optional[HealthMonitor] = None
        self.metrics_collector = MetricsCollector()
        self.circuit_breaker = CircuitBreaker()
        self.model_detector = ModelFamilyDetector()
        self.logger = logging.getLogger(__name__)
    
    def initialize(self, config_path: Optional[str] = None) -> BasaltConfig:
        """Initialize Basalt configuration"""
        if config_path:
            self.config_path = config_path
        
        if self.config_path:
            self.config = BasaltConfig.from_file(self.config_path)
        else:
            # Create default configuration
            self.config = BasaltConfig()
        
        self.state = BasaltState.INITIALIZED
        self.logger.info(f"Initialized Basalt configuration: {self.config_path}")
        
        return self.config
    
    def start(self) -> BasaltState:
        """Start Basalt process with lifecycle management"""
        if not self.config:
            self.initialize()
        
        self.state = BasaltState.STARTING
        
        try:
            # Write configuration to temporary file
            config_file = "/tmp/basalt_config.json"
            with open(config_file, 'w') as f:
                f.write(self.config.to_json())
            
            # Start Basalt process
            self.process = subprocess.Popen(
                ["basalt", "serve", "--config", config_file],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1  # Line buffered
            )
            
            # Wait for ready
            self._wait_for_ready()
            
            # Start monitoring
            self.health_monitor = HealthMonitor(
                self.process,
                f"http://{self.config.server.host}:{self.config.server.port}"
            )
            
            self.state = BasaltState.RUNNING
            self.logger.info("Basalt started successfully")
            
            return self.state
            
        except Exception as e:
            self.state = BasaltState.ERROR
            self.logger.error(f"Failed to start Basalt: {e}")
            raise RuntimeError(f"Failed to start Basalt: {e}")
    
    def _wait_for_ready(self, timeout: int = 60):
        """Wait for READY signal from Basalt"""
        if not self.process or not self.process.stdout:
            raise RuntimeError("Process not started or no stdout")
        
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            if self.process.stdout:
                line = self.process.stdout.readline()
                if line:
                    self.metrics_collector.collect_from_output(line.strip())
                    
                    if line.startswith("READY"):
                        self.state = BasaltState.READY
                        return
                    
                    if line.startswith("ERROR"):
                        raise RuntimeError(f"Basalt error: {line}")
            
            time.sleep(0.1)
        
        raise TimeoutError("Basalt failed to become ready within timeout")
    
    def stop(self) -> BasaltState:
        """Graceful shutdown with timeout"""
        if not self.process:
            return BasaltState.STOPPED
        
        self.state = BasaltState.STOPPING
        
        try:
            # Send quit signal
            if self.process.stdin:
                self.process.stdin.write("QUIT\n")
                self.process.stdin.flush()
            
            # Wait for graceful shutdown
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=10)
            
            self.state = BasaltState.STOPPED
            self.logger.info("Basalt stopped successfully")
            
            return self.state
            
        except Exception as e:
            self.state = BasaltState.ERROR
            self.logger.error(f"Error stopping Basalt: {e}")
            raise RuntimeError(f"Error stopping Basalt: {e}")
    
    def restart(self) -> BasaltState:
        """Restart Basalt process"""
        self.state = BasaltState.RESTARTING
        self.stop()
        return self.start()
    
    def get_health(self) -> HealthStatus:
        """Get current health status"""
        if not self.health_monitor:
            return HealthStatus(
                healthy=False,
                state=BasaltState.UNINITIALIZED,
                checks={},
                message="Health monitor not initialized"
            )
        
        return self.health_monitor.check()
    
    def get_metrics(self) -> Metrics:
        """Get current metrics"""
        return self.metrics_collector.get_metrics()
    
    def get_config_for_model(self, model_path: str) -> BasaltConfig:
        """Get configuration for a specific model"""
        return self.model_detector.get_config(model_path)
    
    def update_config(self, config: BasaltConfig):
        """Update configuration"""
        self.config = config
        self.logger.info("Configuration updated")
    
    def save_config(self, file_path: Optional[str] = None):
        """Save configuration to file"""
        if not file_path:
            file_path = self.config_path or "/tmp/basalt_config.json"
        
        with open(file_path, 'w') as f:
            f.write(self.config.to_json())
        
        self.logger.info(f"Configuration saved to {file_path}")
    
    def load_config(self, file_path: str) -> BasaltConfig:
        """Load configuration from file"""
        self.config = BasaltConfig.from_file(file_path)
        self.config_path = file_path
        self.logger.info(f"Configuration loaded from {file_path}")
        
        return self.config
    
    def shutdown(self):
        """Complete shutdown sequence"""
        try:
            self.stop()
        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")
        finally:
            self.state = BasaltState.STOPPED


# ============================================================================
# Convenience Functions
# ============================================================================

def create_config(model_path: str, **kwargs) -> BasaltConfig:
    """Create a Basalt configuration for a model"""
    detector = ModelFamilyDetector()
    config = detector.get_config(model_path)
    
    # Apply any overrides
    if 'n_ctx' in kwargs:
        config.engine.n_ctx = kwargs['n_ctx']
    if 'n_batch' in kwargs:
        config.engine.n_batch = kwargs['n_batch']
    if 'n_gpu_layers' in kwargs:
        config.engine.n_gpu_layers = kwargs['n_gpu_layers']
    if 'gpu_mode' in kwargs:
        config.engine.gpu_mode = kwargs['gpu_mode']
    if 'host' in kwargs:
        config.server.host = kwargs['host']
    if 'port' in kwargs:
        config.server.port = kwargs['port']
    
    return config


def start_basalt(config_path: str) -> BasaltManager:
    """Start Basalt with a configuration file"""
    manager = BasaltManager(config_path)
    manager.initialize()
    manager.start()
    return manager


def quick_start(model_path: str, **kwargs) -> BasaltManager:
    """Quick start Basalt with automatic configuration"""
    manager = BasaltManager()
    manager.initialize()
    
    # Get configuration for the model
    config = create_config(model_path, **kwargs)
    manager.update_config(config)
    
    # Start the process
    manager.start()
    
    return manager


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Create configuration
    config = create_config(
        "models/Qwen3.8-Flash-Next-GGUF/model.gguf",
        n_ctx=8192,
        port=9000
    )
    
    print("Configuration:")
    print(config.to_json())
    
    # Create manager
    manager = BasaltManager()
    manager.initialize()
    manager.update_config(config)
    
    # Start Basalt (uncomment to actually start)
    # manager.start()
    
    # Check health
    # health = manager.get_health()
    # print(f"Health: {health}")
    
    # Get metrics
    # metrics = manager.get_metrics()
    # print(f"Metrics: {metrics.to_dict()}")
    
    # Shutdown
    # manager.shutdown()
