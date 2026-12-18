#!/usr/bin/env python3
"""Test script to verify Basalt reasoning_effort implementation."""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sys
sys.path.insert(0, '.')

from benchmark.http_benchmark_thread import HTTPBenchmarkRunner

def test_reasoning_effort():
    """Test that reasoning_effort is correctly determined."""
    
    # Test Basalt model
    basalt_runner = HTTPBenchmarkRunner(model_path="models/Qwen3.8-Flash-Next-GGUF/model.basalt")
    basalt_effort = basalt_runner._get_reasoning_effort()
    assert basalt_effort == "max", f"Expected 'max' for Basalt model, got {basalt_effort}"
    print("✓ Basalt model correctly returns 'max' reasoning effort")
    
    # Test llama.cpp model
    llama_runner = HTTPBenchmarkRunner(model_path="models/llama-2-7b.gguf")
    llama_effort = llama_runner._get_reasoning_effort()
    assert llama_effort is None, f"Expected None for llama.cpp model, got {llama_effort}"
    print("✓ llama.cpp model correctly returns None reasoning effort")
    
    # Test case insensitive detection
    basalt_runner_upper = HTTPBenchmarkRunner(model_path="models/MODEL.BASALT")
    upper_effort = basalt_runner_upper._get_reasoning_effort()
    assert upper_effort == "max", f"Expected 'max' for uppercase Basalt model, got {upper_effort}"
    print("✓ Uppercase Basalt model correctly returns 'max' reasoning effort")
    
    print("\n✅ All tests passed!")

if __name__ == "__main__":
    test_reasoning_effort()
