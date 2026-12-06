#!/usr/bin/env python3
"""
Basalt Integration Examples for llauncher

This script demonstrates various ways to integrate Basalt with llauncher
using the basalt_integration module.
"""

import logging
from basalt_integration import (
    BasaltManager, 
    create_config, 
    quick_start,
    BasaltConfig,
    ModelConfig,
    EngineConfig,
    ServerConfig
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def example_1_basic_usage():
    """Example 1: Basic usage with automatic configuration"""
    print("\n=== Example 1: Basic Usage ===")
    
    # Quick start with automatic configuration detection
    manager = quick_start(
        "models/Qwen3.8-Flash-Next-GGUF/model.gguf",
        n_ctx=8192,
        port=9000
    )
    
    print(f"Manager created with config: {manager.config.to_dict()}")
    print(f"State: {manager.state}")
    
    # In a real scenario, you would start the process:
    # manager.start()
    # ... perform operations ...
    # manager.shutdown()


def example_2_custom_configuration():
    """Example 2: Custom configuration"""
    print("\n=== Example 2: Custom Configuration ===")
    
    # Create configuration manually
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
    
    print("Custom Configuration:")
    print(config.to_json())
    
    # Create manager with custom config
    manager = BasaltManager()
    manager.initialize()
    manager.update_config(config)
    
    print(f"Configuration updated: {manager.config.to_dict()}")


def example_3_model_family_detection():
    """Example 3: Model family detection"""
    print("\n=== Example 3: Model Family Detection ===")
    
    models = [
        "models/Qwen3.8-Flash-Next-GGUF/model.gguf",
        "models/DeepSeek-V4.1-Flash/model.gguf",
        "models/Gemma-4/model.gguf",
        "models/GLM-5.3-Flash/model.gguf",
        "models/Unknown-Model/model.gguf"
    ]
    
    detector = manager.model_detector
    
    for model in models:
        config = detector.get_config(model)
        strategy = detector.detect(model)
        print(f"\nModel: {model}")
        print(f"Strategy: {strategy.__class__.__name__}")
        print(f"Engine: {config.engine.to_dict()}")


def example_4_multiple_models():
    """Example 4: Managing multiple models"""
    print("\n=== Example 4: Multiple Models ===")
    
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
    
    print("Multiple Model Configuration:")
    print(config.to_json())


def example_5_configuration_management():
    """Example 5: Configuration management"""
    print("\n=== Example 5: Configuration Management ===")
    
    manager = BasaltManager()
    manager.initialize()
    
    # Get configuration for different models
    qwen_config = manager.get_config_for_model("models/Qwen3.8-Flash-Next-GGUF/model.gguf")
    deepseek_config = manager.get_config_for_model("models/DeepSeek-V4.1-Flash/model.gguf")
    
    print(f"Qwen config: {qwen_config.engine.to_dict()}")
    print(f"DeepSeek config: {deepseek_config.engine.to_dict()}")
    
    # Update configuration
    manager.update_config(qwen_config)
    
    # Save configuration
    manager.save_config("/tmp/basalt_config_example.json")
    print("Configuration saved to /tmp/basalt_config_example.json")
    
    # Load configuration
    loaded_config = manager.load_config("/tmp/basalt_config_example.json")
    print(f"Configuration loaded: {loaded_config.to_dict()}")


def example_6_health_and_metrics():
    """Example 6: Health monitoring and metrics"""
    print("\n=== Example 6: Health and Metrics ===")
    
    manager = BasaltManager()
    manager.initialize()
    manager.update_config(create_config("models/Qwen3.8-Flash-Next-GGUF/model.gguf"))
    
    # Simulate starting the process (in real usage, this would actually start Basalt)
    # manager.start()
    
    # Check health
    # health = manager.get_health()
    # print(f"Health status: {health}")
    # print(f"Checks: {health.checks}")
    
    # Get metrics
    # metrics = manager.get_metrics()
    # print(f"Metrics: {metrics.to_dict()}")
    # print(f"Prometheus format:\n{metrics.to_prometheus()}")
    
    print("Health and metrics examples shown (commented out for demo)")


def example_7_circuit_breaker():
    """Example 7: Circuit breaker pattern"""
    print("\n=== Example 7: Circuit Breaker Pattern ===")
    
    manager = BasaltManager()
    manager.initialize()
    
    # The circuit breaker is automatically used for operations
    # Here's how it works:
    
    def risky_operation():
        """Simulate a risky operation"""
        import random
        if random.random() < 0.7:  # 70% failure rate
            raise Exception("Operation failed")
        return "Success"
    
    # Use circuit breaker to protect operations
    for i in range(5):
        try:
            result = manager.circuit_breaker.call(risky_operation)
            print(f"Attempt {i+1}: {result}")
        except Exception as e:
            print(f"Attempt {i+1}: {e}")
        
        # Check circuit breaker state
        print(f"Circuit breaker state: {manager.circuit_breaker.state}")
        print(f"Failure count: {manager.circuit_breaker.failure_count}")
        print()


def main():
    """Run all examples"""
    print("Basalt Integration Examples for llauncher")
    print("=" * 50)
    
    examples = [
        example_1_basic_usage,
        example_2_custom_configuration,
        example_3_model_family_detection,
        example_4_multiple_models,
        example_5_configuration_management,
        example_6_health_and_metrics,
        example_7_circuit_breaker,
    ]
    
    for example in examples:
        try:
            example()
        except Exception as e:
            logger.error(f"Error in {example.__name__}: {e}")
    
    print("\n" + "=" * 50)
    print("All examples completed successfully!")


if __name__ == "__main__":
    main()
