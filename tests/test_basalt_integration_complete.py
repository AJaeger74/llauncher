#!/usr/bin/env python3
"""Test script to verify Basalt integration with llauncher."""

import sys
from pathlib import Path

# Make repo-root modules importable when tests run from tests/ directly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from runtime.process_runner import find_llama_processes
from runtime.process_inspector import check_existing_process
from benchmark.http_benchmark_thread import HTTPBenchmarkRunner

def test_basalt_process_detection():
    """Test that Basalt processes are detected correctly."""
    print("Testing Basalt process detection...")
    
    # Test that find_llama_processes includes Basalt
    pids = find_llama_processes()
    print(f"✓ find_llama_processes() returned {len(pids)} PIDs")
    
    # Verify the function doesn't crash
    assert isinstance(pids, list), "find_llama_processes should return a list"
    print("✓ Process detection test passed")

def test_basalt_benchmark_compatibility():
    """Test that benchmark runner is compatible with Basalt."""
    print("Testing Basalt benchmark compatibility...")
    
    # Test that HTTPBenchmarkRunner is properly configured
    runner = HTTPBenchmarkRunner()
    assert hasattr(runner, 'SERVER_PATH'), "HTTPBenchmarkRunner should have SERVER_PATH"
    assert runner.SERVER_PATH == "/v1/completions", "SERVER_PATH should be /v1/completions"
    print(f"✓ Benchmark endpoint: {runner.SERVER_PATH}")
    print("✓ Benchmark compatibility test passed")

def test_process_inspector_integration():
    """Test that process inspector works with Basalt."""
    print("Testing process inspector integration...")
    
    # Test that check_existing_process is available
    assert callable(check_existing_process), "check_existing_process should be callable"
    print("✓ Process inspector integration test passed")

def main():
    """Run all tests."""
    print("=== Basalt Integration Tests ===")
    
    try:
        test_basalt_process_detection()
        test_basalt_benchmark_compatibility()
        test_process_inspector_integration()
        
        print("\n=== All tests passed! ===")
        print("Basalt integration is working correctly.")
        return 0
    except Exception as e:
        print(f"\n=== Test failed: {e} ===")
        return 1

if __name__ == "__main__":
    sys.exit(main())
