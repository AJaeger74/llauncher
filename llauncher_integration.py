"""
Basalt-llauncher Integration Module

This module provides the specific integration layer between Basalt and llauncher,
connecting the core Basalt integration patterns to llauncher's process management,
configuration system, and health monitoring infrastructure.
"""

import subprocess
import json
import yaml
import time
import logging
from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum
import psutil
import requests
from basalt_integration import (
    BasaltManager, BasaltConfig, ModelConfig, EngineConfig, 
    ServerConfig, HealthMonitor, MetricsCollector, CircuitBreaker
)

logger = logging.getLogger(__name__)


class LlauncherIntegrationState(Enum):
    """States for llauncher-Basalt integration"""
    DISCONNECTED = "disconnected"
    CONNECTING = "connecting"
    CONNECTED = "connected"
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    ERROR = "error"


@dataclass
class LlauncherBasaltConfig:
    """Configuration for llauncher-Basalt integration"""
    llauncher_endpoint: str = "http://localhost:8080"
    basalt_binary: str = "basalt"
    process_manager: str = "subprocess"  # subprocess, systemd, docker
    health_check_interval: int = 30
    startup_timeout: int = 60
    shutdown_timeout: int = 30
    metrics_port: int = 9090
    log_level: str = "INFO"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "llauncher_endpoint": self.llauncher_endpoint,
            "basalt_binary": self.basalt_binary,
            "process_manager": self.process_manager,
            "health_check_interval": self.health_check_interval,
            "startup_timeout": self.startup_timeout,
            "shutdown_timeout": self.shutdown_timeout,
            "metrics_port": self.metrics_port,
            "log_level": self.log_level
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'LlauncherBasaltConfig':
        """Create from dictionary"""
        return cls(
            llauncher_endpoint=data.get("llauncher_endpoint", "http://localhost:8080"),
            basalt_binary=data.get("basalt_binary", "basalt"),
            process_manager=data.get("process_manager", "subprocess"),
            health_check_interval=data.get("health_check_interval", 30),
            startup_timeout=data.get("startup_timeout", 60),
            shutdown_timeout=data.get("shutdown_timeout", 30),
            metrics_port=data.get("metrics_port", 9090),
            log_level=data.get("log_level", "INFO")
        )


class LlauncherProcessManager:
    """Process manager for Basalt integration with llauncher"""
    
    def __init__(self, config: LlauncherBasaltConfig):
        self.config = config
        self.process: Optional[subprocess.Popen] = None
        self.process_id: Optional[int] = None
        self.start_time: Optional[float] = None
        
    def start_basalt(self, config_path: str, extra_args: Optional[List[str]] = None) -> bool:
        """Start Basalt process with llauncher integration"""
        try:
            cmd = [self.config.basalt_binary, "serve", "--config", config_path]
            if extra_args:
                cmd.extend(extra_args)
            
            logger.info(f"Starting Basalt process: {' '.join(cmd)}")
            
            self.process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=lambda: os.setpgrp()  # Create new process group
            )
            
            self.process_id = self.process.pid
            self.start_time = time.time()
            
            logger.info(f"Basalt process started with PID: {self.process_id}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to start Basalt process: {e}")
            return False
    
    def stop_basalt(self, graceful: bool = True) -> bool:
        """Stop Basalt process gracefully"""
        if not self.process:
            return True
            
        try:
            if graceful:
                logger.info("Sending SIGTERM to Basalt process")
                self.process.terminate()
                
                # Wait for graceful shutdown
                try:
                    self.process.wait(timeout=self.config.shutdown_timeout)
                    logger.info("Basalt process stopped gracefully")
                except subprocess.TimeoutExpired:
                    logger.warning("Graceful shutdown timeout, forcing termination")
                    self.process.kill()
                    self.process.wait()
            else:
                logger.info("Forcefully killing Basalt process")
                self.process.kill()
                self.process.wait()
            
            self.process = None
            self.process_id = None
            return True
            
        except Exception as e:
            logger.error(f"Error stopping Basalt process: {e}")
            return False
    
    def restart_basalt(self, config_path: str) -> bool:
        """Restart Basalt process"""
        logger.info("Restarting Basalt process")
        
        # Stop current process
        self.stop_basalt()
        
        # Wait a moment
        time.sleep(1)
        
        # Start new process
        return self.start_basalt(config_path)
    
    def get_process_status(self) -> Dict[str, Any]:
        """Get current process status"""
        if not self.process:
            return {"status": "stopped", "pid": None}
        
        try:
            ps_process = psutil.Process(self.process.pid)
            return {
                "status": "running" if ps_process.is_running() else "stopped",
                "pid": self.process.pid,
                "memory_mb": ps_process.memory_info().rss / 1024 / 1024,
                "cpu_percent": ps_process.cpu_percent(),
                "uptime_seconds": time.time() - self.start_time if self.start_time else 0
            }
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return {"status": "error", "pid": self.process.pid, "error": "Process not accessible"}


class LlauncherHealthMonitor:
    """Health monitoring for llauncher-Basalt integration"""
    
    def __init__(self, config: LlauncherBasaltConfig):
        self.config = config
        self.health_status = LlauncherIntegrationState.DISCONNECTED
        self.last_check: Optional[float] = None
        self.health_history: List[Dict[str, Any]] = []
        
    def check_llauncher_health(self) -> bool:
        """Check llauncher endpoint health"""
        try:
            response = requests.get(
                f"{self.config.llauncher_endpoint}/health",
                timeout=5
            )
            return response.status_code == 200
        except requests.RequestException:
            return False
    
    def check_basalt_health(self, process_manager: LlauncherProcessManager) -> bool:
        """Check Basalt process health"""
        status = process_manager.get_process_status()
        return status.get("status") == "running"
    
    def check_integration_health(self, process_manager: LlauncherProcessManager) -> Dict[str, Any]:
        """Comprehensive integration health check"""
        checks = {
            "llauncher_endpoint": self.check_llauncher_health(),
            "basalt_process": self.check_basalt_health(process_manager),
            "process_responsive": False,
            "metrics_available": False
        }
        
        # Check if Basalt process is responsive
        if checks["basalt_process"]:
            try:
                # Try to connect to Basalt API
                response = requests.get(
                    f"{self.config.llauncher_endpoint}/api/tags",
                    timeout=5
                )
                checks["process_responsive"] = response.status_code == 200
                checks["metrics_available"] = response.status_code == 200
            except requests.RequestException:
                checks["process_responsive"] = False
        
        # Update overall health status
        all_healthy = all(checks.values())
        some_healthy = any(checks.values())
        
        if all_healthy:
            self.health_status = LlauncherIntegrationState.HEALTHY
        elif some_healthy:
            self.health_status = LlauncherIntegrationState.DEGRADED
        else:
            self.health_status = LlauncherIntegrationState.ERROR
        
        # Record health check
        health_record = {
            "timestamp": time.time(),
            "status": self.health_status.value,
            "checks": checks,
            "process_status": process_manager.get_process_status()
        }
        
        self.health_history.append(health_record)
        self.last_check = time.time()
        
        # Keep only last 100 checks
        if len(self.health_history) > 100:
            self.health_history = self.health_history[-100:]
        
        return health_record
    
    def get_health_summary(self) -> Dict[str, Any]:
        """Get health summary"""
        return {
            "current_status": self.health_status.value,
            "last_check": self.last_check,
            "total_checks": len(self.health_history),
            "healthy_checks": sum(1 for h in self.health_history if h["status"] == "healthy"),
            "degraded_checks": sum(1 for h in self.health_history if h["status"] == "degraded"),
            "error_checks": sum(1 for h in self.health_history if h["status"] == "error")
        }


class LlauncherMetricsCollector:
    """Metrics collection for llauncher-Basalt integration"""
    
    def __init__(self, config: LlauncherBasaltConfig):
        self.config = config
        self.metrics_history: List[Dict[str, Any]] = []
        
    def collect_metrics(self, process_manager: LlauncherProcessManager, 
                       health_monitor: LlauncherHealthMonitor) -> Dict[str, Any]:
        """Collect comprehensive metrics"""
        metrics = {
            "timestamp": time.time(),
            "process_metrics": process_manager.get_process_status(),
            "health_metrics": health_monitor.get_health_summary(),
            "integration_metrics": self._collect_integration_metrics()
        }
        
        self.metrics_history.append(metrics)
        
        # Keep only last 1000 metrics
        if len(self.metrics_history) > 1000:
            self.metrics_history = self.metrics_history[-1000:]
        
        return metrics
    
    def _collect_integration_metrics(self) -> Dict[str, Any]:
        """Collect integration-specific metrics"""
        return {
            "uptime_seconds": time.time() - (self.metrics_history[0]["timestamp"] if self.metrics_history else time.time()),
            "total_metrics_collected": len(self.metrics_history),
            "average_memory_usage": self._calculate_average_memory(),
            "average_cpu_usage": self._calculate_average_cpu()
        }
    
    def _calculate_average_memory(self) -> float:
        """Calculate average memory usage"""
        if not self.metrics_history:
            return 0.0
        
        memory_values = [
            m["process_metrics"].get("memory_mb", 0) 
            for m in self.metrics_history 
            if "memory_mb" in m["process_metrics"]
        ]
        
        return sum(memory_values) / len(memory_values) if memory_values else 0.0
    
    def _calculate_average_cpu(self) -> float:
        """Calculate average CPU usage"""
        if not self.metrics_history:
            return 0.0
        
        cpu_values = [
            m["process_metrics"].get("cpu_percent", 0) 
            for m in self.metrics_history 
            if "cpu_percent" in m["process_metrics"]
        ]
        
        return sum(cpu_values) / len(cpu_values) if cpu_values else 0.0
    
    def export_prometheus_metrics(self) -> str:
        """Export metrics in Prometheus format"""
        if not self.metrics_history:
            return ""
        
        latest = self.metrics_history[-1]
        process_metrics = latest["process_metrics"]
        health_metrics = latest["health_metrics"]
        integration_metrics = latest["integration_metrics"]
        
        prometheus_output = []
        
        # Process metrics
        if "memory_mb" in process_metrics:
            prometheus_output.append(f"basalt_memory_mb {process_metrics['memory_mb']}")
        if "cpu_percent" in process_metrics:
            prometheus_output.append(f"basalt_cpu_percent {process_metrics['cpu_percent']}")
        if "uptime_seconds" in process_metrics:
            prometheus_output.append(f"basalt_uptime_seconds {process_metrics['uptime_seconds']}")
        
        # Health metrics
        status_map = {"healthy": 1, "degraded": 0.5, "error": 0}
        status = health_metrics.get("current_status", "unknown")
        prometheus_output.append(f"basalt_health_status {status_map.get(status, 0)}")
        prometheus_output.append(f"basalt_total_health_checks {health_metrics.get('total_checks', 0)}")
        
        # Integration metrics
        prometheus_output.append(f"basalt_integration_uptime_seconds {integration_metrics.get('uptime_seconds', 0)}")
        prometheus_output.append(f"basalt_average_memory_mb {integration_metrics.get('average_memory_usage', 0)}")
        prometheus_output.append(f"basalt_average_cpu_percent {integration_metrics.get('average_cpu_usage', 0)}")
        
        return "\n".join(prometheus_output)


class LlauncherBasaltIntegration:
    """Main integration class for llauncher-Basalt"""
    
    def __init__(self, config: Optional[LlauncherBasaltConfig] = None):
        self.config = config or LlauncherBasaltConfig()
        self.state = LlauncherIntegrationState.DISCONNECTED
        
        # Initialize components
        self.process_manager = LlauncherProcessManager(self.config)
        self.health_monitor = LlauncherHealthMonitor(self.config)
        self.metrics_collector = LlauncherMetricsCollector(self.config)
        
        # Initialize core Basalt components
        self.basalt_manager = BasaltManager()
        self.circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=60)
        
        logger.info("Initialized llauncher-Basalt integration")
    
    def connect(self, config_path: str) -> bool:
        """Connect to llauncher and start Basalt"""
        try:
            self.state = LlauncherIntegrationState.CONNECTING
            logger.info("Connecting to llauncher and starting Basalt")
            
            # Start Basalt process
            if not self.process_manager.start_basalt(config_path):
                self.state = LlauncherIntegrationState.ERROR
                return False
            
            # Wait for startup
            time.sleep(5)
            
            # Check health
            health_check = self.health_monitor.check_integration_health(self.process_manager)
            
            if health_check["status"] == "healthy":
                self.state = LlauncherIntegrationState.HEALTHY
                logger.info("Successfully connected to llauncher and started Basalt")
                return True
            else:
                self.state = LlauncherIntegrationState.DEGRADED
                logger.warning("Basalt started but health checks indicate degraded state")
                return True  # Still return True as process is running
            
        except Exception as e:
            self.state = LlauncherIntegrationState.ERROR
            logger.error(f"Failed to connect to llauncher: {e}")
            return False
    
    def disconnect(self) -> bool:
        """Disconnect from llauncher and stop Basalt"""
        try:
            logger.info("Disconnecting from llauncher and stopping Basalt")
            
            success = self.process_manager.stop_basalt()
            
            if success:
                self.state = LlauncherIntegrationState.DISCONNECTED
                logger.info("Successfully disconnected from llauncher")
            
            return success
            
        except Exception as e:
            logger.error(f"Error disconnecting from llauncher: {e}")
            return False
    
    def health_check(self) -> Dict[str, Any]:
        """Perform health check"""
        return self.health_monitor.check_integration_health(self.process_manager)
    
    def collect_metrics(self) -> Dict[str, Any]:
        """Collect metrics"""
        return self.metrics_collector.collect_metrics(
            self.process_manager, 
            self.health_monitor
        )
    
    def get_status(self) -> Dict[str, Any]:
        """Get current integration status"""
        return {
            "state": self.state.value,
            "config": self.config.to_dict(),
            "process_status": self.process_manager.get_process_status(),
            "health_summary": self.health_monitor.get_health_summary(),
            "metrics_summary": {
                "total_collected": len(self.metrics_collector.metrics_history)
            }
        }
    
    def export_metrics(self, format: str = "prometheus") -> str:
        """Export metrics in specified format"""
        if format.lower() == "prometheus":
            return self.metrics_collector.export_prometheus_metrics()
        elif format.lower() == "json":
            return json.dumps(self.metrics_collector.metrics_history, indent=2)
        else:
            raise ValueError(f"Unsupported format: {format}")


# Convenience functions
def create_llauncher_integration(config_dict: Optional[Dict[str, Any]] = None) -> LlauncherBasaltIntegration:
    """Create llauncher-Basalt integration with configuration"""
    config = LlauncherBasaltConfig.from_dict(config_dict or {})
    return LlauncherBasaltIntegration(config)


def quick_llauncher_integration(config_path: str, **kwargs) -> LlauncherBasaltIntegration:
    """Quick llauncher integration setup"""
    config = LlauncherBasaltConfig(**kwargs)
    integration = LlauncherBasaltIntegration(config)
    
    # Connect immediately
    integration.connect(config_path)
    
    return integration


# Example usage
if __name__ == "__main__":
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    # Create integration
    integration = quick_llauncher_integration(
        "basalt_config.json",
        llauncher_endpoint="http://localhost:8080",
        basalt_binary="basalt"
    )
    
    # Check status
    status = integration.get_status()
    print(f"Integration status: {status['state']}")
    
    # Collect metrics
    metrics = integration.collect_metrics()
    print(f"Metrics collected: {len(metrics)}")
    
    # Export metrics
    prometheus_metrics = integration.export_metrics("prometheus")
    print("Prometheus metrics:")
    print(prometheus_metrics)
