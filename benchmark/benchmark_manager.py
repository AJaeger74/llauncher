#!/usr/bin/env python3
"""Benchmark orchestration for llauncher - manages benchmark lifecycle."""

import time
from pathlib import Path

try:
    from core.i18n import I18nManager
    _gettext = I18nManager.get_instance().gettext
except Exception:
    def _gettext(key):
        return key


class BenchmarkManager:
    """Manages HTTP-based benchmark execution and state."""
    
    def __init__(self, window):
        """Initialize with reference to main window.
        
        Args:
            window: Main llauncher window instance (provides UI access)
        """
        self.window = window
        self.bench_thread = None
        self._last_benchmark_command = None
    
    def run_benchmark_streaming(self):
        """Run HTTP-based benchmark in streaming mode for live display.
        
        Orchestrates benchmark execution without direct UI manipulation.
        Signals are emitted to update UI via connected slots.
        """
        # Build and store command for benchmark completion handler
        self._last_benchmark_command = self.window.build_full_command()
        
        # Enable cancel button during benchmark
        if hasattr(self.window, 'cancel_bench_btn'):
            self.window.cancel_bench_btn.setEnabled(True)
        
        # Ensure we don't have a stale benchmark thread (the runner lives on
        # the manager, not on the window — window.bench_thread is always None)
        bench_thread = self.bench_thread
        if bench_thread and bench_thread.isRunning():
            from PyQt6.QtWidgets import QMessageBox
            QMessageBox.warning(self.window, _gettext("msg_bench_running_title"), _gettext("msg_bench_running"))
            return
        
        self.window.debug_text.clear()
        self.window.status_label.setText(_gettext("status_benchmark_live"))
        
        # Start GPU monitoring during benchmark (if not already running)
        if not hasattr(self.window, 'gpu_monitor') or not self.window.gpu_monitor.isRunning():
            from runtime.gpu_monitor import GPUMonitor
            self.window.gpu_monitor = GPUMonitor()
            self.window.gpu_monitor._window = self.window  # Engine-Erkennung + Host/Port-Auflösung
            self.window.gpu_monitor.gpu_update.connect(self.window.update_gpu_display)
            self.window.gpu_monitor.start()
        
        # Get max_tokens from -n slider (default 64)
        n_slider_data = self.window.param_sliders.get("-n")
        if n_slider_data and isinstance(n_slider_data, dict) and "slider" in n_slider_data:
            max_tokens = n_slider_data["slider"].value()
        else:
            max_tokens = 64
        
        # Import benchmark runner and create thread
        from benchmark.http_benchmark_thread import HTTPBenchmarkRunner
        
        self.bench_thread = HTTPBenchmarkRunner(
            max_tokens=max_tokens,
            server_pid=self._server_pid_for_benchmark(),
            streaming=True,
            model_path=self.window.selected_model
        )
        self.bench_thread.output_signal.connect(self.window.on_benchmark_output)
        self.bench_thread.status_signal.connect(self.window.status_label.setText)
        self.bench_thread.finished_signal.connect(self.window.on_benchmark_finished)
        self.bench_thread.token_update_signal.connect(self.window.on_benchmark_token_update)
        self.bench_thread.start()
    
    def run_benchmark(self):
        """Run HTTP-based benchmark in standard (non-streaming) mode."""
        # Clear debug text to avoid parsing old benchmark data
        self.window.debug_text.clear()
        
        # Build and store command for benchmark completion handler
        self._last_benchmark_command = self.window.build_full_command()
        
        # Enable cancel button during benchmark
        if hasattr(self.window, 'cancel_bench_btn'):
            self.window.cancel_bench_btn.setEnabled(True)
        
        # Get max_tokens from -n slider (default 64)
        n_slider_data = self.window.param_sliders.get("-n")
        if n_slider_data and isinstance(n_slider_data, dict) and "slider" in n_slider_data:
            max_tokens = n_slider_data["slider"].value()
        else:
            max_tokens = 64
        
        # Import benchmark runner and create thread
        from benchmark.http_benchmark_thread import HTTPBenchmarkRunner
        
        self.bench_thread = HTTPBenchmarkRunner(
            max_tokens=max_tokens,
            server_pid=self._server_pid_for_benchmark(),
            streaming=False,
            model_path=self.window.selected_model
        )
        self.bench_thread.output_signal.connect(self.window.on_benchmark_output)
        self.bench_thread.status_signal.connect(self.window.status_label.setText)
        self.bench_thread.finished_signal.connect(self.window.on_benchmark_finished)
        self.bench_thread.token_update_signal.connect(self.window.on_benchmark_token_update)
        self.bench_thread.start()
    
    def _server_pid_for_benchmark(self):
        """PID whose --port/--host the benchmark should follow: the launcher's
        own runner when it started the server, else the adopted external one."""
        runner = getattr(self.window, 'runner', None)
        try:
            if runner and runner.isRunning():
                return runner.get_pid()
        except Exception:
            pass
        return getattr(self.window, 'external_runner_pid', None)

    def cancel_benchmark(self):
        """Cancel the currently running benchmark."""
        print("[DEBUG] cancel_benchmark() called!")  # Terminal output for debugging
        
        bench_thread = self.bench_thread
        if not bench_thread:
            self.window.debug_text.append(_gettext("msg_bench_cancel_no_thread"))
            return
        
        # Signal cancellation to the thread - call cancel() method directly
        self.window.debug_text.append(_gettext("msg_bench_cancelling").format(thread=bench_thread))
        
        if hasattr(bench_thread, '_cancelled') and hasattr(bench_thread, 'cancel'):
            bench_thread._cancelled = True
            # Call cancel() which writes to pipe AND closes socket
            bench_thread.cancel()
            self.window.debug_text.append(_gettext("msg_bench_cancel_sent"))
        else:
            self.window.debug_text.append(_gettext("msg_bench_cancel_missing").format(attrs=dir(bench_thread)))
        
        if hasattr(self.window, 'cancel_bench_btn'):
            self.window.cancel_bench_btn.setEnabled(False)
    
    def get_last_benchmark_command(self):
        """Return the last benchmark command that was executed."""
        return self._last_benchmark_command
    
    def is_benchmark_running(self):
        """Check if a benchmark is currently running."""
        bench_thread = self.bench_thread
        return bench_thread is not None and bench_thread.isRunning()
