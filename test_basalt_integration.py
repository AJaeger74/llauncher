"""
Tests for Basalt Integration Module
"""

import unittest
import json
import tempfile
import os
from basalt_integration import (
    BasaltConfigAdapter,
    ModelFamilyDetector,
    MetricsCollector,
    BasaltHealthMonitor,
    CircuitBreaker,
    BasaltSupervisor,
    BasaltErrorHandler,
    create_basalt_supervisor,
    CONFIG_TEMPLATES
)


class TestBasaltConfigAdapter(unittest.TestCase):
    """Test configuration adapter"""
    
    def setUp(self):
        self.adapter = BasaltConfigAdapter()
    
    def test_to_basalt_config(self):
        """Test conversion from llauncher to Basalt config"""
        llauncher_config = {
            'engine': 'basalt',
            'model_path': 'models/test.gguf',
            'params': {
                'n_ctx': 8192,
                'n_batch': 1024,
                'n_gpu_layers': -1,
                'gpu_mode': 'tensor',
                'host': '0.0.0.0',
                'port': 8080,
                'gpu_devices': '0,1',
                'kv_cache_type': 'q8_0'
            }
        }
        
        basalt_config = self.adapter.to_basalt_config(llauncher_config)
        
        self.assertIn('engine', basalt_config)
        self.assertIn('server', basalt_config)
        self.assertIn('models', basalt_config)
        self.assertEqual(basalt_config['engine']['n_ctx'], 8192)
        self.assertEqual(basalt_config['server']['port'], 8080)
        self.assertEqual(basalt_config['models'][0]['model'], 'models/test.gguf')
    
    def test_from_basalt_config(self):
        """Test conversion from Basalt to llauncher config"""
        basalt_config = {
            'engine': {
                'n_ctx': 4096,
                'n_batch': 512,
                'n_gpu_layers': -1,
                'gpu_mode': 'tensor'
            },
            'server': {
                'host': '0.0.0.0',
                'port': 8080
            },
            'models': [{
                'model': 'models/test.gguf',
                'gpu': '0',
                'kv': 'q4_0'
            }]
        }
        
        llauncher_config = self.adapter.from_basalt_config(basalt_config)
        
        self.assertEqual(llauncher_config['engine'], 'basalt')
        self.assertEqual(llauncher_config['model_path'], 'models/test.gguf')
        self.assertEqual(llauncher_config['params']['n_ctx'], 4096)
    
    def test_validation(self):
        """Test config validation"""
        invalid_config = {'engine': {}, 'server': {}}
        
        with self.assertRaises(ValueError):
            self.adapter._validate_config(invalid_config)


class TestModelFamilyDetector(unittest.TestCase):
    """Test model family detection"""
    
    def setUp(self):
        self.detector = ModelFamilyDetector()
    
    def test_qwen_detection(self):
        """Test Qwen model detection"""
        strategy = self.detector.detect("models/Qwen3.8-FN-GGUF/model.gguf")
        self.assertEqual(strategy.__class__.__name__, 'QwenStrategy')
    
    def test_deepseek_detection(self):
        """Test DeepSeek model detection"""
        strategy = self.detector.detect("models/DeepSeek-7B/model.gguf")
        self.assertEqual(strategy.__class__.__name__, 'DeepSeekStrategy')
    
    def test_gemma_detection(self):
        """Test Gemma model detection"""
        strategy = self.detector.detect("models/Gemma-2B/model.gguf")
        self.assertEqual(strategy.__class__.__name__, 'GemmaStrategy')
    
    def test_glm_detection(self):
        """Test GLM model detection"""
        strategy = self.detector.detect("models/GLM-5.3/model.gguf")
        self.assertEqual(strategy.__class__.__name__, 'GLMStrategy')
    
    def test_default_detection(self):
        """Test default fallback"""
        strategy = self.detector.detect("models/Unknown-Model/model.gguf")
        self.assertEqual(strategy.__class__.__name__, 'DefaultStrategy')
    
    def test_config_generation(self):
        """Test config generation for detected family"""
        config = self.detector.get_config_for_model("models/Qwen3.8-FN-GGUF/model.gguf")
        
        self.assertIn('engine', config)
        self.assertIn('models', config)
        self.assertEqual(config['engine']['n_ctx'], 4096)


class TestMetricsCollector(unittest.TestCase):
    """Test metrics collection"""
    
    def setUp(self):
        self.collector = MetricsCollector()
    
    def test_done_line_parsing(self):
        """Test parsing DONE lines"""
        self.collector.collect_from_output("DONE 100 500 stop")
        
        metrics = self.collector.get_metrics()
        self.assertEqual(metrics['basalt_tokens_total'], 100)
        self.assertIn('basalt_latency_ms_avg', metrics)
    
    def test_error_counting(self):
        """Test error counting"""
        self.collector.collect_from_output("ERROR context_overflow")
        self.collector.collect_from_output("ERROR oom")
        
        metrics = self.collector.get_metrics()
        self.assertEqual(metrics['basalt_errors_total'], 2)
    
    def test_prometheus_expose(self):
        """Test Prometheus format exposure"""
        self.collector.collect_from_output("DONE 50 250 stop")
        
        prometheus_output = self.collector.expose_prometheus()
        
        self.assertIn('# TYPE', prometheus_output)
        self.assertIn('basalt_tokens_total', prometheus_output)


class TestCircuitBreaker(unittest.TestCase):
    """Test circuit breaker pattern"""
    
    def setUp(self):
        self.breaker = CircuitBreaker(failure_threshold=3, timeout=1)
    
    def test_success_resets_failure_count(self):
        """Test that success resets failure count"""
        def successful_func():
            return "success"
        
        result = self.breaker.call(successful_func)
        self.assertEqual(result, "success")
        self.assertEqual(self.breaker.failure_count, 0)
        self.assertEqual(self.breaker.state, 'CLOSED')
    
    def test_failure_increments_count(self):
        """Test that failure increments count"""
        def failing_func():
            raise Exception("test error")
        
        with self.assertRaises(Exception):
            self.breaker.call(failing_func)
        
        self.assertEqual(self.breaker.failure_count, 1)
        self.assertEqual(self.breaker.state, 'CLOSED')
    
    def test_circuit_opens_after_threshold(self):
        """Test that circuit opens after threshold failures"""
        def failing_func():
            raise Exception("test error")
        
        # Fail 3 times to reach threshold
        for i in range(3):
            with self.assertRaises(Exception):
                self.breaker.call(failing_func)
        
        self.assertEqual(self.breaker.state, 'OPEN')


class TestBasaltErrorHandler(unittest.TestCase):
    """Test error handling"""
    
    def setUp(self):
        # Create a mock supervisor
        self.supervisor = BasaltSupervisor("test_config.json")
        self.handler = BasaltErrorHandler(self.supervisor)
    
    def test_context_overflow_handling(self):
        """Test context overflow error handling"""
        error_data = {'current_context': 4096}
        result = self.handler.handle_error('context_overflow', error_data)
        
        self.assertEqual(result['action'], 'reduce_context')
        self.assertEqual(result['new_context'], 2048)
    
    def test_oom_handling(self):
        """Test OOM error handling"""
        error_data = {'current_batch': 512, 'current_layers': -1}
        result = self.handler.handle_error('oom', error_data)
        
        self.assertEqual(result['action'], 'reduce_memory')
        self.assertEqual(result['new_batch'], 256)
    
    def test_timeout_handling(self):
        """Test timeout error handling"""
        error_data = {'current_timeout': 30}
        result = self.handler.handle_error('timeout', error_data)
        
        self.assertEqual(result['action'], 'increase_timeout')
        self.assertEqual(result['new_timeout'], 60)


class TestConfigTemplates(unittest.TestCase):
    """Test configuration templates"""
    
    def test_qwen_template_exists(self):
        """Test that Qwen template exists"""
        self.assertIn('basalt-qwen-7b', CONFIG_TEMPLATES)
        
        template = CONFIG_TEMPLATES['basalt-qwen-7b']
        self.assertIn('engine', template)
        self.assertIn('params', template)
        self.assertEqual(template['params']['n_ctx'], 4096)
    
    def test_deepseek_template_exists(self):
        """Test that DeepSeek template exists"""
        self.assertIn('basalt-deepseek-7b', CONFIG_TEMPLATES)
        
        template = CONFIG_TEMPLATES['basalt-deepseek-7b']
        self.assertEqual(template['params']['n_ctx'], 8192)


class TestFactoryFunction(unittest.TestCase):
    """Test factory function"""
    
    def test_create_supervisor(self):
        """Test supervisor creation"""
        supervisor = create_basalt_supervisor("models/Qwen3.8-FN-GGUF/model.gguf")
        
        self.assertIsNotNone(supervisor)
        self.assertIsNotNone(supervisor.config_path)
        self.assertEqual(supervisor.api_endpoint, "http://localhost:8080")
        
        # Clean up temp file
        if os.path.exists(supervisor.config_path):
            os.unlink(supervisor.config_path)
    
    def test_create_supervisor_with_overrides(self):
        """Test supervisor creation with config overrides"""
        overrides = {
            'engine': {'n_ctx': 8192},
            'server': {'port': 9090}
        }
        
        supervisor = create_basalt_supervisor(
            "models/Qwen3.8-FN-GGUF/model.gguf",
            overrides
        )
        
        self.assertIsNotNone(supervisor)
        
        # Clean up temp file
        if os.path.exists(supervisor.config_path):
            os.unlink(supervisor.config_path)


def run_tests():
    """Run all tests"""
    unittest.main(verbosity=2)


if __name__ == '__main__':
    run_tests()
