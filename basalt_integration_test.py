#!/usr/bin/env python3
"""
Test suite for Basalt Integration Module

Run with: python -m pytest basalt_integration_test.py -v
"""

import unittest
import json
import tempfile
import os
from unittest.mock import Mock, patch, mock_open
from basalt_integration import (
    BasaltManager,
    BasaltConfig,
    ModelConfig,
    EngineConfig,
    ServerConfig,
    HealthCheck,
    HealthStatus,
    BasaltState,
    ModelFamilyDetector,
    QwenStrategy,
    DeepSeekStrategy,
    GemmaStrategy,
    GLMStrategy,
    DefaultStrategy,
    CircuitBreaker,
    CircuitBreakerOpenError,
    MetricsCollector,
    Metrics,
    HealthMonitor,
    create_config,
    quick_start
)


class TestModelConfig(unittest.TestCase):
    """Test ModelConfig dataclass"""
    
    def test_model_config_creation(self):
        """Test creating a ModelConfig"""
        config = ModelConfig(
            model_path="models/test.gguf",
            gpu="0",
            kv="q4_0"
        )
        
        self.assertEqual(config.model_path, "models/test.gguf")
        self.assertEqual(config.gpu, "0")
        self.assertEqual(config.kv, "q4_0")
    
    def test_model_config_to_dict(self):
        """Test converting ModelConfig to dict"""
        config = ModelConfig(
            model_path="models/test.gguf",
            gpu="1",
            kv="q8_0"
        )
        
        result = config.to_dict()
        expected = {
            "model": "models/test.gguf",
            "gpu": "1",
            "kv": "q8_0"
        }
        
        self.assertEqual(result, expected)
    
    def test_model_config_from_dict(self):
        """Test creating ModelConfig from dict"""
        data = {
            "model": "models/test.gguf",
            "gpu": "2",
            "kv": "q4_1"
        }
        
        config = ModelConfig.from_dict(data)
        
        self.assertEqual(config.model_path, "models/test.gguf")
        self.assertEqual(config.gpu, "2")
        self.assertEqual(config.kv, "q4_1")


class TestEngineConfig(unittest.TestCase):
    """Test EngineConfig dataclass"""
    
    def test_engine_config_defaults(self):
        """Test EngineConfig default values"""
        config = EngineConfig()
        
        self.assertEqual(config.n_ctx, 4096)
        self.assertEqual(config.n_batch, 512)
        self.assertEqual(config.n_gpu_layers, -1)
        self.assertEqual(config.gpu_mode, "tensor")
    
    def test_engine_config_custom(self):
        """Test EngineConfig with custom values"""
        config = EngineConfig(
            n_ctx=8192,
            n_batch=1024,
            n_gpu_layers=2,
            gpu_mode="pipeline"
        )
        
        self.assertEqual(config.n_ctx, 8192)
        self.assertEqual(config.n_batch, 1024)
        self.assertEqual(config.n_gpu_layers, 2)
        self.assertEqual(config.gpu_mode, "pipeline")
    
    def test_engine_config_to_dict(self):
        """Test converting EngineConfig to dict"""
        config = EngineConfig(n_ctx=16384, n_batch=2048)
        result = config.to_dict()
        
        self.assertEqual(result["n_ctx"], 16384)
        self.assertEqual(result["n_batch"], 2048)


class TestServerConfig(unittest.TestCase):
    """Test ServerConfig dataclass"""
    
    def test_server_config_defaults(self):
        """Test ServerConfig default values"""
        config = ServerConfig()
        
        self.assertEqual(config.host, "0.0.0.0")
        self.assertEqual(config.port, 8080)
    
    def test_server_config_custom(self):
        """Test ServerConfig with custom values"""
        config = ServerConfig(host="127.0.0.1", port=9000)
        
        self.assertEqual(config.host, "127.0.0.1")
        self.assertEqual(config.port, 9000)
    
    def test_server_config_to_dict(self):
        """Test converting ServerConfig to dict"""
        config = ServerConfig(host="localhost", port=3000)
        result = config.to_dict()
        
        self.assertEqual(result["host"], "localhost")
        self.assertEqual(result["port"], 3000)


class TestBasaltConfig(unittest.TestCase):
    """Test BasaltConfig dataclass"""
    
    def test_basalt_config_defaults(self):
        """Test BasaltConfig default values"""
        config = BasaltConfig()
        
        self.assertEqual(config.version, 2)
        self.assertEqual(len(config.models), 0)
        self.assertIsInstance(config.engine, EngineConfig)
        self.assertIsInstance(config.server, ServerConfig)
    
    def test_basalt_config_to_json(self):
        """Test converting BasaltConfig to JSON"""
        config = BasaltConfig(
            models=[ModelConfig("models/test.gguf")],
            engine=EngineConfig(n_ctx=8192),
            server=ServerConfig(port=9000)
        )
        
        json_str = config.to_json()
        parsed = json.loads(json_str)
        
        self.assertEqual(parsed["version"], 2)
        self.assertEqual(len(parsed["models"]), 1)
        self.assertEqual(parsed["engine"]["n_ctx"], 8192)
        self.assertEqual(parsed["server"]["port"], 9000)
    
    def test_basalt_config_from_dict(self):
        """Test creating BasaltConfig from dict"""
        data = {
            "version": 2,
            "models": [
                {"model": "models/test.gguf", "gpu": "0", "kv": "q4_0"}
            ],
            "engine": {
                "n_ctx": 8192,
                "n_batch": 1024,
                "n_gpu_layers": -1,
                "gpu_mode": "tensor"
            },
            "server": {
                "host": "0.0.0.0",
                "port": 8080
            }
        }
        
        config = BasaltConfig.from_dict(data)
        
        self.assertEqual(config.version, 2)
        self.assertEqual(len(config.models), 1)
        self.assertEqual(config.models[0].model_path, "models/test.gguf")
        self.assertEqual(config.engine.n_ctx, 8192)
        self.assertEqual(config.server.port, 8080)
    
    def test_basalt_config_from_json(self):
        """Test creating BasaltConfig from JSON string"""
        json_str = """{
            "version": 2,
            "models": [
                {"model": "models/test.gguf", "gpu": "0", "kv": "q4_0"}
            ],
            "engine": {"n_ctx": 4096, "n_batch": 512, "n_gpu_layers": -1, "gpu_mode": "tensor"},
            "server": {"host": "0.0.0.0", "port": 8080}
        }"""
        
        config = BasaltConfig.from_json(json_str)
        
        self.assertEqual(config.version, 2)
        self.assertEqual(len(config.models), 1)
        self.assertEqual(config.models[0].model_path, "models/test.gguf")
    
    def test_basalt_config_from_file(self):
        """Test creating BasaltConfig from file"""
        config_data = {
            "version": 2,
            "models": [
                {"model": "models/test.gguf", "gpu": "0", "kv": "q4_0"}
            ],
            "engine": {"n_ctx": 4096, "n_batch": 512, "n_gpu_layers": -1, "gpu_mode": "tensor"},
            "server": {"host": "0.0.0.0", "port": 8080}
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config_data, f)
            temp_path = f.name
        
        try:
            config = BasaltConfig.from_file(temp_path)
            
            self.assertEqual(config.version, 2)
            self.assertEqual(len(config.models), 1)
            self.assertEqual(config.models[0].model_path, "models/test.gguf")
        finally:
            os.unlink(temp_path)


class TestModelFamilyStrategies(unittest.TestCase):
    """Test ModelFamilyStrategy implementations"""
    
    def test_qwen_strategy_detection(self):
        """Test QwenStrategy detection"""
        strategy = QwenStrategy()
        
        self.assertTrue(strategy.detect("models/Qwen3.8-Flash-Next/model.gguf"))
        self.assertTrue(strategy.detect("models/qwen4/model.gguf"))
        self.assertFalse(strategy.detect("models/deepseek/model.gguf"))
    
    def test_qwen_strategy_config(self):
        """Test QwenStrategy configuration"""
        strategy = QwenStrategy()
        config = strategy.get_config("models/Qwen3.8-Flash-Next/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(len(config.models), 1)
        self.assertEqual(config.engine.n_ctx, 4096)
        self.assertEqual(config.engine.n_batch, 512)
    
    def test_deepseek_strategy_detection(self):
        """Test DeepSeekStrategy detection"""
        strategy = DeepSeekStrategy()
        
        self.assertTrue(strategy.detect("models/DeepSeek-V4.1-Flash/model.gguf"))
        self.assertTrue(strategy.detect("models/deepseek41/model.gguf"))
        self.assertFalse(strategy.detect("models/qwen/model.gguf"))
    
    def test_deepseek_strategy_config(self):
        """Test DeepSeekStrategy configuration"""
        strategy = DeepSeekStrategy()
        config = strategy.get_config("models/DeepSeek-V4.1-Flash/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(config.engine.n_ctx, 8192)
        self.assertEqual(config.engine.n_batch, 1024)
    
    def test_gemma_strategy_detection(self):
        """Test GemmaStrategy detection"""
        strategy = GemmaStrategy()
        
        self.assertTrue(strategy.detect("models/Gemma-4/model.gguf"))
        self.assertTrue(strategy.detect("models/gemma4/model.gguf"))
        self.assertFalse(strategy.detect("models/qwen/model.gguf"))
    
    def test_gemma_strategy_config(self):
        """Test GemmaStrategy configuration"""
        strategy = GemmaStrategy()
        config = strategy.get_config("models/Gemma-4/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(config.engine.n_ctx, 2048)
        self.assertEqual(config.engine.n_batch, 256)
    
    def test_glm_strategy_detection(self):
        """Test GLMStrategy detection"""
        strategy = GLMStrategy()
        
        self.assertTrue(strategy.detect("models/GLM-5.3-Flash/model.gguf"))
        self.assertTrue(strategy.detect("models/glm5next/model.gguf"))
        self.assertFalse(strategy.detect("models/qwen/model.gguf"))
    
    def test_glm_strategy_config(self):
        """Test GLMStrategy configuration"""
        strategy = GLMStrategy()
        config = strategy.get_config("models/GLM-5.3-Flash/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(config.engine.n_ctx, 4096)
        self.assertEqual(config.engine.n_batch, 512)
    
    def test_default_strategy_detection(self):
        """Test DefaultStrategy detection (always matches)"""
        strategy = DefaultStrategy()
        
        self.assertTrue(strategy.detect("any/model/path.gguf"))
        self.assertTrue(strategy.detect("models/Unknown/model.gguf"))
    
    def test_default_strategy_config(self):
        """Test DefaultStrategy configuration"""
        strategy = DefaultStrategy()
        config = strategy.get_config("models/Unknown/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        # Should use default values
        self.assertEqual(config.engine.n_ctx, 4096)
        self.assertEqual(config.engine.n_batch, 512)


class TestModelFamilyDetector(unittest.TestCase):
    """Test ModelFamilyDetector"""
    
    def test_detector_qwen(self):
        """Test detector with Qwen model"""
        detector = ModelFamilyDetector()
        config = detector.get_config("models/Qwen3.8-Flash-Next/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(config.engine.n_ctx, 4096)
    
    def test_detector_deepseek(self):
        """Test detector with DeepSeek model"""
        detector = ModelFamilyDetector()
        config = detector.get_config("models/DeepSeek-V4.1-Flash/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(config.engine.n_ctx, 8192)
    
    def test_detector_gemma(self):
        """Test detector with Gemma model"""
        detector = ModelFamilyDetector()
        config = detector.get_config("models/Gemma-4/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(config.engine.n_ctx, 2048)
    
    def test_detector_glm(self):
        """Test detector with GLM model"""
        detector = ModelFamilyDetector()
        config = detector.get_config("models/GLM-5.3-Flash/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(config.engine.n_ctx, 4096)
    
    def test_detector_unknown_model(self):
        """Test detector with unknown model (fallback to default)"""
        detector = ModelFamilyDetector()
        config = detector.get_config("models/Unknown-Model/model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        # Should use default values
        self.assertEqual(config.engine.n_ctx, 4096)


class TestCircuitBreaker(unittest.TestCase):
    """Test CircuitBreaker pattern"""
    
    def test_circuit_breaker_initial_state(self):
        """Test initial state of circuit breaker"""
        breaker = CircuitBreaker(failure_threshold=3, timeout=60)
        
        self.assertEqual(breaker.state, "CLOSED")
        self.assertEqual(breaker.failure_count, 0)
        self.assertEqual(breaker.failure_threshold, 3)
        self.assertEqual(breaker.timeout, 60)
    
    def test_circuit_breaker_successful_call(self):
        """Test successful call through circuit breaker"""
        breaker = CircuitBreaker()
        
        def successful_operation():
            return "success"
        
        result = breaker.call(successful_operation)
        
        self.assertEqual(result, "success")
        self.assertEqual(breaker.state, "CLOSED")
        self.assertEqual(breaker.failure_count, 0)
    
    def test_circuit_breaker_failed_call(self):
        """Test failed call through circuit breaker"""
        breaker = CircuitBreaker()
        
        def failing_operation():
            raise Exception("Operation failed")
        
        with self.assertRaises(Exception):
            breaker.call(failing_operation)
        
        self.assertEqual(breaker.failure_count, 1)
        self.assertEqual(breaker.state, "CLOSED")  # Still closed after 1 failure
    
    def test_circuit_breaker_opens_after_threshold(self):
        """Test circuit breaker opens after threshold failures"""
        breaker = CircuitBreaker(failure_threshold=3)
        
        def failing_operation():
            raise Exception("Operation failed")
        
        # Cause 3 failures
        for _ in range(3):
            with self.assertRaises(Exception):
                breaker.call(failing_operation)
        
        self.assertEqual(breaker.failure_count, 3)
        self.assertEqual(breaker.state, "OPEN")
        
        # Next call should raise CircuitBreakerOpenError
        def successful_operation():
            return "success"
        
        with self.assertRaises(CircuitBreakerOpenError):
            breaker.call(successful_operation)
    
    def test_circuit_breaker_half_open_after_timeout(self):
        """Test circuit breaker goes to half-open after timeout"""
        breaker = CircuitBreaker(failure_threshold=2, timeout=1)  # 1 second timeout
        
        def failing_operation():
            raise Exception("Operation failed")
        
        # Cause 2 failures to open the circuit
        for _ in range(2):
            with self.assertRaises(Exception):
                breaker.call(failing_operation)
        
        self.assertEqual(breaker.state, "OPEN")
        
        # Wait for timeout
        import time
        time.sleep(1.1)
        
        def successful_operation():
            return "success"
        
        # Should go to half-open and succeed
        result = breaker.call(successful_operation)
        
        self.assertEqual(result, "success")
        self.assertEqual(breaker.state, "CLOSED")
    
    def test_circuit_breaker_manual_reset(self):
        """Test manual reset of circuit breaker"""
        breaker = CircuitBreaker(failure_threshold=2)
        
        def failing_operation():
            raise Exception("Operation failed")
        
        # Cause failures to open the circuit
        for _ in range(2):
            with self.assertRaises(Exception):
                breaker.call(failing_operation)
        
        self.assertEqual(breaker.state, "OPEN")
        
        # Manually reset
        breaker.reset()
        
        self.assertEqual(breaker.state, "CLOSED")
        self.assertEqual(breaker.failure_count, 0)


class TestMetricsCollector(unittest.TestCase):
    """Test MetricsCollector"""
    
    def test_metrics_collector_initial_state(self):
        """Test initial state of metrics collector"""
        collector = MetricsCollector()
        metrics = collector.get_metrics()
        
        self.assertEqual(metrics.tokens_total, 0)
        self.assertEqual(metrics.requests_total, 0)
        self.assertEqual(metrics.latency_ms_avg, 0.0)
        self.assertEqual(metrics.errors_total, 0)
    
    def test_metrics_collector_done_line(self):
        """Test parsing DONE line"""
        collector = MetricsCollector()
        
        # Simulate DONE line: "DONE 100 500"
        collector.collect_from_output("DONE 100 500")
        
        metrics = collector.get_metrics()
        self.assertEqual(metrics.tokens_total, 100)
        self.assertEqual(metrics.requests_total, 1)
        self.assertEqual(metrics.latency_ms_avg, 500.0)
    
    def test_metrics_collector_multiple_done_lines(self):
        """Test parsing multiple DONE lines"""
        collector = MetricsCollector()
        
        collector.collect_from_output("DONE 100 500")
        collector.collect_from_output("DONE 200 1000")
        
        metrics = collector.get_metrics()
        self.assertEqual(metrics.tokens_total, 300)
        self.assertEqual(metrics.requests_total, 2)
        self.assertEqual(metrics.latency_ms_avg, 750.0)  # (500 + 1000) / 2
    
    def test_metrics_collector_error_line(self):
        """Test parsing ERROR line"""
        collector = MetricsCollector()
        
        collector.collect_from_output("ERROR: Some error occurred")
        
        metrics = collector.get_metrics()
        self.assertEqual(metrics.errors_total, 1)
    
    def test_metrics_collector_prometheus_format(self):
        """Test Prometheus format output"""
        collector = MetricsCollector()
        collector.collect_from_output("DONE 100 500")
        
        metrics = collector.get_metrics()
        prometheus_output = metrics.to_prometheus()
        
        self.assertIn("basalt_tokens_total", prometheus_output)
        self.assertIn("basalt_requests_total", prometheus_output)
        self.assertIn("basalt_latency_ms_avg", prometheus_output)


class TestHealthMonitor(unittest.TestCase):
    """Test HealthMonitor"""
    
    def test_health_monitor_initial_state(self):
        """Test initial state of health monitor"""
        monitor = HealthMonitor()
        
        self.assertEqual(monitor.state, BasaltState.UNINITIALIZED)
        self.assertIsNone(monitor.last_check)
        self.assertEqual(len(monitor.health_history), 0)
    
    def test_health_check_with_no_process(self):
        """Test health check with no process"""
        monitor = HealthMonitor()
        status = monitor.check()
        
        self.assertFalse(status.healthy)
        self.assertEqual(status.state, BasaltState.ERROR)
        self.assertIn("process_alive", status.checks)
    
    def test_health_check_with_mock_process(self):
        """Test health check with mock process"""
        mock_process = Mock()
        mock_process.poll.return_value = None  # Process is running
        
        monitor = HealthMonitor(process=mock_process)
        # Keep the test hermetic: the API check must not depend on a live
        # server or on 'requests' being installed (it is not a dependency).
        monitor._check_api_endpoint = lambda: HealthCheck("api_endpoint", True)
        status = monitor.check()
        
        self.assertTrue(status.healthy)
        self.assertEqual(status.state, BasaltState.RUNNING)
        self.assertTrue(status.checks["process_alive"])
    
    def test_health_history_tracking(self):
        """Test health history tracking"""
        monitor = HealthMonitor()
        
        # Perform multiple health checks
        monitor.check()
        monitor.check()
        monitor.check()
        
        self.assertEqual(len(monitor.health_history), 3)
        
        # Test limiting history
        recent = monitor.get_health_history(limit=2)
        self.assertEqual(len(recent), 2)


class TestBasaltManager(unittest.TestCase):
    """Test BasaltManager"""
    
    def test_manager_initialization(self):
        """Test BasaltManager initialization"""
        manager = BasaltManager()
        
        self.assertEqual(manager.state, BasaltState.UNINITIALIZED)
        self.assertIsNone(manager.config)
        self.assertIsNone(manager.process)
    
    def test_manager_initialize_with_default_config(self):
        """Test initializing manager with default config"""
        manager = BasaltManager()
        config = manager.initialize()
        
        self.assertEqual(manager.state, BasaltState.INITIALIZED)
        self.assertIsNotNone(config)
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(config.version, 2)
    
    def test_manager_initialize_with_config_path(self):
        """Test initializing manager with config file path"""
        config_data = {
            "version": 2,
            "models": [
                {"model": "models/test.gguf", "gpu": "0", "kv": "q4_0"}
            ],
            "engine": {"n_ctx": 8192, "n_batch": 1024, "n_gpu_layers": -1, "gpu_mode": "tensor"},
            "server": {"host": "0.0.0.0", "port": 8080}
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config_data, f)
            temp_path = f.name
        
        try:
            manager = BasaltManager()
            config = manager.initialize(temp_path)
            
            self.assertEqual(manager.state, BasaltState.INITIALIZED)
            self.assertEqual(config.version, 2)
            self.assertEqual(len(config.models), 1)
            self.assertEqual(config.models[0].model_path, "models/test.gguf")
        finally:
            os.unlink(temp_path)
    
    def test_manager_update_config(self):
        """Test updating manager configuration"""
        manager = BasaltManager()
        manager.initialize()
        
        new_config = BasaltConfig(
            models=[ModelConfig("models/new_model.gguf")],
            engine=EngineConfig(n_ctx=16384),
            server=ServerConfig(port=9000)
        )
        
        manager.update_config(new_config)
        
        self.assertEqual(manager.config.models[0].model_path, "models/new_model.gguf")
        self.assertEqual(manager.config.engine.n_ctx, 16384)
        self.assertEqual(manager.config.server.port, 9000)
    
    def test_manager_save_config(self):
        """Test saving configuration"""
        manager = BasaltManager()
        manager.initialize()
        
        with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
            temp_path = f.name
        
        try:
            manager.save_config(temp_path)
            
            # Verify file was created and contains valid JSON
            with open(temp_path, 'r') as f:
                saved_config = json.load(f)
            
            self.assertEqual(saved_config["version"], 2)
            self.assertIn("models", saved_config)
            self.assertIn("engine", saved_config)
            self.assertIn("server", saved_config)
        finally:
            os.unlink(temp_path)
    
    def test_manager_load_config(self):
        """Test loading configuration"""
        config_data = {
            "version": 2,
            "models": [
                {"model": "models/test.gguf", "gpu": "0", "kv": "q4_0"}
            ],
            "engine": {"n_ctx": 8192, "n_batch": 1024, "n_gpu_layers": -1, "gpu_mode": "tensor"},
            "server": {"host": "0.0.0.0", "port": 8080}
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump(config_data, f)
            temp_path = f.name
        
        try:
            manager = BasaltManager()
            config = manager.load_config(temp_path)
            
            self.assertEqual(manager.config_path, temp_path)
            self.assertEqual(config.version, 2)
            self.assertEqual(len(config.models), 1)
        finally:
            os.unlink(temp_path)
    
    def test_manager_get_config_for_model(self):
        """Test getting configuration for specific model"""
        manager = BasaltManager()
        manager.initialize()
        
        qwen_config = manager.get_config_for_model("models/Qwen3.8-Flash-Next/model.gguf")
        deepseek_config = manager.get_config_for_model("models/DeepSeek-V4.1-Flash/model.gguf")
        
        self.assertIsInstance(qwen_config, BasaltConfig)
        self.assertIsInstance(deepseek_config, BasaltConfig)
        
        # Qwen should have 4096 context
        self.assertEqual(qwen_config.engine.n_ctx, 4096)
        
        # DeepSeek should have 8192 context
        self.assertEqual(deepseek_config.engine.n_ctx, 8192)


class TestConvenienceFunctions(unittest.TestCase):
    """Test convenience functions"""
    
    def test_create_config(self):
        """Test create_config function"""
        config = create_config(
            "models/Qwen3.8-Flash-Next/model.gguf",
            n_ctx=8192,
            port=9000
        )
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(len(config.models), 1)
        self.assertEqual(config.models[0].model_path, "models/Qwen3.8-Flash-Next/model.gguf")
        self.assertEqual(config.engine.n_ctx, 8192)
        self.assertEqual(config.server.port, 9000)
    
    def test_create_config_defaults(self):
        """Test create_config with default parameters"""
        config = create_config("models/test_model.gguf")
        
        self.assertIsInstance(config, BasaltConfig)
        self.assertEqual(len(config.models), 1)
        self.assertEqual(config.models[0].model_path, "models/test_model.gguf")
        # Should use defaults from strategy
        self.assertEqual(config.engine.n_ctx, 4096)


def run_tests():
    """Run all tests"""
    unittest.main(verbosity=2)


if __name__ == "__main__":
    run_tests()
