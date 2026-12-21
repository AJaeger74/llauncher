#!/usr/bin/env python3
"""HTTP-based benchmark thread for llauncher - runs asynchronously with streaming support."""

import json, os, select, socket, threading, time, re, traceback, uuid
from pathlib import Path


def safe_add_int(a, b):
    """Safely add two values, treating None as 0 and converting strings to int."""
    a = int(a) if a is not None else 0
    b = int(b) if b is not None else 0
    return a + b


from PyQt6.QtCore import QThread, pyqtSignal


class HTTPBenchmarkRunner(QThread):
    """Runs a single HTTP benchmark request without blocking the UI.
    
    Compatible with both llama.cpp servers and Basalt servers, as both
    support the OpenAI API with /v1/completions endpoints.
    """
    
    output_signal = pyqtSignal(str)
    status_signal = pyqtSignal(str)
    finished_signal = pyqtSignal(float, int)
    token_update_signal = pyqtSignal(int)  # Emit current token count
    server_log_signal = pyqtSignal(str)  # Server console log lines for parsing timing metrics
    
    SERVER_HOST = "127.0.0.1"
    SERVER_PORT = 8080
    SERVER_PATH = "/v1/completions"
    
    def __init__(self, max_tokens: int = 64, server_pid: int | None = None, streaming: bool = False, model_path: str = None):
        super().__init__()
        
        # Load config but DON'T emit signals yet (thread not started)
        config_path = Path.home() / ".llauncher" / "config.json"
        if not config_path.exists():
            benchmark_cfg = {"prompt": "", "max_tokens": 64, "temperature": 0.8, "top_p": 0.95}
        else:
            try:
                with open(config_path, 'r') as f:
                    config = json.load(f)
                benchmark_cfg = config.get("benchmark", {}) if config else {}
            except Exception:
                benchmark_cfg = {"prompt": "", "max_tokens": 256}
        
        self.benchmark_cfg = benchmark_cfg
        self.raw_prompt = benchmark_cfg.get("prompt", "")
        self.server_pid = server_pid
        self.streaming = streaming
        self.model_path = model_path
        self._cancelled = False
        self._cancel_read, self._cancel_write = os.pipe()
        self._sock = None  # Underlying socket for cancellation unblocking
        self._conn = None  # HTTP connection object — close this for reliable cancellation
        self._stream_buffer = ""
        self._context_content = ""  # Will be loaded in run()
        
        # Timing metrics for detailed reporting
        self._metrics: dict = {
            "preload_time": None,
            "inference_time": None,
            "generation_time": None,
            "prefill_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "prompt_eval_time": None,
            "eval_time": None,
        }
        
        # Server log metrics (from llama.cpp console output)
        self._server_log_metrics = {}
    
    def cancel(self):
        if self._cancelled:
            return
        self._cancelled = True
        try:
            os.write(self._cancel_write, b"x")
        except Exception:
            pass
        # Close the http.client connection (streaming mode)
        if self._conn:
            try:
                self._conn.close()
            except Exception:
                pass
        # For urllib (standard benchmark), close the raw socket directly
        # This interrupts the blocking response.read() call
        if self._sock:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
                self._sock.close()
            except Exception:
                pass
    
    def _apply_chat_template_to_prompt(self, prompt: str, model_path: str = None) -> str:
        if not model_path:
            return prompt
        if str(model_path).lower().endswith('.basalt'):
            # Basalts /v1/completions fährt den Roh-Prompt fort — kein Chat-
            # Template clientseitig; die Engine bringt ihr eigenes Template
            # für die Chat-Endpunkte mit.
            return prompt
        try:
            from engines.chat_templates import detect_model_family, apply_chat_template
            model_family = detect_model_family(model_path)
            self.output_signal.emit(f"DEBUG: Using template for family: {model_family}\n")
            return apply_chat_template(prompt, model_family)
        except Exception as e:
            self.output_signal.emit(f"Chat template warning: {e}\n")
            return prompt
    
    def _parse_server_log_for_metrics(self, log_line: str):
        """Parse llama.cpp server console log for timing metrics.
        
        Format from llama.cpp:
        eval time =   14916.36 ms /  2115 tokens (    7.05 ms per token,   141.79 tokens per second)
        prompt eval time =    1834.08 ms /  9945 tokens (    0.18 ms per token,  5422.33 tokens per second)
        total time =   16750.44 ms / 12060 tokens
        """
        import re
        
        # Parse eval time (generation)
        match = re.search(r'eval\s+time\s*=\s*([\d.]+)\s+ms\s*/\s*(\d+)\s+tokens', log_line, re.IGNORECASE)
        if match:
            self._server_log_metrics['eval_time_ms'] = float(match.group(1))
            self._server_log_metrics['gen_tokens'] = int(match.group(2))
        
        # Parse prompt eval time (prefill)
        match = re.search(r'prompt\s+eval\s+time\s*=\s*([\d.]+)\s+ms\s*/\s*(\d+)\s+tokens', log_line, re.IGNORECASE)
        if match:
            self._server_log_metrics['prompt_eval_time_ms'] = float(match.group(1))
            self._server_log_metrics['prefill_tokens'] = int(match.group(2))
        
        # Parse total time
        match = re.search(r'total\s+time\s*=\s*([\d.]+)\s+ms\s*/\s*(\d+)\s+tokens', log_line, re.IGNORECASE)
        if match:
            self._server_log_metrics['total_time_ms'] = float(match.group(1))
            self._server_log_metrics['total_tokens'] = int(match.group(2))
        
        # Update _metrics from server logs if available
        if self._server_log_metrics.get('eval_time_ms'):
            self._metrics['eval_time'] = self._server_log_metrics['eval_time_ms'] / 1000
        
        if self._server_log_metrics.get('prompt_eval_time_ms'):
            self._metrics['prompt_eval_time'] = self._server_log_metrics['prompt_eval_time_ms'] / 1000
        
        if self._server_log_metrics.get('prefill_tokens'):
            self._metrics['prefill_tokens'] = self._server_log_metrics['prefill_tokens']
        
        if self._server_log_metrics.get('total_time_ms'):
            self._metrics['total_time'] = self._server_log_metrics['total_time_ms'] / 1000

        # Update completion_tokens and total_tokens from server logs
        if self._server_log_metrics.get('gen_tokens'):
            self._metrics["completion_tokens"] = self._server_log_metrics['gen_tokens']

        if self._server_log_metrics.get('total_tokens'):
            self._metrics["total_tokens"] = self._server_log_metrics['total_tokens']
    
    def _extract_pdf_text(self, pdf_path: str) -> str:
        from core.dependencies import ensure_pymupdf
        pymupdf = ensure_pymupdf(message_cb=self.output_signal.emit)
        if pymupdf is None:
            self.output_signal.emit("PDF text extraction unavailable (PyMuPDF missing).\n")
            return ""
        try:
            text_parts = []
            doc = pymupdf.open(pdf_path)
            for page in doc:
                text = page.get_text()
                if text.strip():
                    text_parts.append(text)
            doc.close()
            return '\n\n'.join(text_parts)
        except Exception as e:
            self.output_signal.emit(f"PyMuPDF failed: {e}\n")
            return ""
    
    def _load_benchmark_file(self):
        """Load benchmark file and return context content."""
        benchmark_file_path = self.benchmark_cfg.get("benchmark_file_path", "")
        self.output_signal.emit(f"DEBUG: benchmark_file_path='{benchmark_file_path}'\n")
        
        if not benchmark_file_path:
            self.output_signal.emit("WARNING: No benchmark_file_path in config!\n")
            return ""
        
        try:
            self.output_signal.emit(f"Loading file: {benchmark_file_path}\n")
            file_ext = Path(benchmark_file_path).suffix.lower()
            self.output_signal.emit(f"DEBUG: file_ext='{file_ext}'\n")
            
            if file_ext == '.pdf':
                context = self._extract_pdf_text(benchmark_file_path)
                self.output_signal.emit(f"DEBUG: PDF extraction result: {len(context)} chars\n")
                if not context:
                    raise Exception("PDF extraction failed")
            else:
                with open(benchmark_file_path, 'r', encoding='utf-8') as f:
                    context = f.read()
                self.output_signal.emit(f"DEBUG: TXT read result: {len(context)} chars\n")
            
            self.output_signal.emit(f"File loaded: {benchmark_file_path} ({len(context)} chars)\n")
            return context
            
        except Exception as e:
            self.output_signal.emit(f"Error loading benchmark file: {e}\n")
            self.output_signal.emit(f"DEBUG: traceback:\n{traceback.format_exc()}\n")
            return ""
    
    def _clean_text_for_display(self, text):
        # Remove <think> blocks
        cleaned = re.sub(r'<think>.*?</think>', ' ', text, flags=re.DOTALL)
        cleaned = re.sub(r'</think>', ' ', cleaned, flags=re.DOTALL)
        # Remove generic XML tags
        cleaned = re.sub(r'<\w+>', ' ', cleaned)
        # Remove ANSI escape codes (colors)
        cleaned = re.sub(r'\x1b\[[0-9;]*m', ' ', cleaned)
        
       # Remove llama.cpp server internal logs that leak into the text stream
        # We replace with a space ' ' instead of '' to prevent words from merging
        log_patterns = [
            r'\[TPS: [0-9.]+\]',
            r'slot\s+print_timing: .*',
            r'prompt\s+eval\s+time\s+=\s+.*',
            r'eval\s+time\s+=\s+.*',
            r'total\s+time\s+=\s+.*',
            r'slot\s+release: .*',
            r'srv\s+update_slots: .*'
        ]
        for pattern in log_patterns:
            cleaned = re.sub(pattern, ' ', cleaned, flags=re.MULTILINE)
            
        return cleaned

    def _get_reasoning_effort(self) -> str:
        """Get reasoning effort for Basalt models.
        
        Basalt requires explicit reasoning effort specification in queries.
        Maximum reasoning ("max") is requested for benchmarks to match API performance.
        
        Valid Basalt values: none, low, medium, high, xhigh, max, maximum
        """
        # Check if model path indicates Basalt
        if self.model_path and str(self.model_path).lower().endswith('.basalt'):
            # Request maximum reasoning for Basalt benchmarks
            return "max"
        
        # For llama.cpp models, no reasoning effort needed (default behavior)
        return None
    
    def _is_basalt_model(self) -> bool:
        """Check if the current model is a Basalt model."""
        return bool(self.model_path and str(self.model_path).lower().endswith('.basalt'))
    
    @staticmethod
    def _cache_bust_nonce() -> str:
        """Eindeutige Nonce fuer Cache-Busting. Basalt nutzt den KV-Cache fuer
        einen passenden Prompt-Praefix; eine pro Lauf eindeutige Nonce ganz
        vorne erzwingt einen kalten Prefill (Server meldet prompt_ms, der
        timings-Block mit Preload/Gen-Aufschluesselung ist vorhanden)."""
        return f"[[bmk-{int(time.time())}-{uuid.uuid4().hex[:8]}]]"
    
    def run(self):
        self.output_signal.emit(f"DEBUG: run() started!\n")
        
        # Load benchmark file in run() where signals work
        self._context_content = self._load_benchmark_file()
        
        # Combine prompt with context
        if self._context_content:
            self.raw_prompt = f"{self._context_content}\n\n{self.raw_prompt}"
            self.output_signal.emit(f"DEBUG: Combined prompt length: {len(self.raw_prompt)} chars\n")
        
        # Cache busting: eine eindeutige Nonce ganz vorne macht jeden
        # Benchmark-Lauf zum KALTEN Prefill. Basalt nutzt den KV-Cache fuer
        # einen passenden Prompt-Praefix; ohne das wuerde ein wiederholter
        # Benchmark-Prompt aus dem Cache kommen, die Engine meldet kein
        # prompt_ms und der timings-Block (Preload/Gen-Aufschluesselung)
        # fehlt komplett. Die Nonce sitzt VOR dem Chat-Template, damit sie
        # auch bei chat-templated Prompts den Praefix bricht.
        self.raw_prompt = f"{self._cache_bust_nonce()}\n{self.raw_prompt}"
        
        # Build final prompt
        self.prompt = self._apply_chat_template_to_prompt(self.raw_prompt, self.model_path)
        self.output_signal.emit(f"DEBUG: Final prompt length: {len(self.prompt)} chars\n")
        
        # Actual server process (--port/--host) statt fest 8080 verfolgen —
        # Basalt-Server und llama-server kennen beide Flags. Ohne
        # server_pid greinen die Defaults (beide Engines: 8080).
        host, port = self.SERVER_HOST, self.SERVER_PORT
        if self.server_pid:
            import psutil
            try:
                cmd = psutil.Process(int(self.server_pid)).cmdline()
                for i, arg in enumerate(cmd):
                    if arg == '--port' and i + 1 < len(cmd):
                        port = int(cmd[i + 1])
                    elif arg == '--host' and i + 1 < len(cmd):
                        h = cmd[i + 1]
                        host = '127.0.0.1' if h in ('0.0.0.0', '::', '*') else h
            except (psutil.Error, OSError, ValueError):
                pass
        # Basalt requires /v1/chat/completions for reasoning support
        # (/v1/completions explicitly has "no thinking")
        if self._is_basalt_model():
            path = "/v1/chat/completions"
        else:
            path = self.SERVER_PATH
        url = f"http://{host}:{port}{path}"
        
        if self._is_basalt_model():
            # Basalt: Use chat completions format with reasoning_effort
            # The /v1/completions endpoint doesn't support thinking/reasoning
            data = {
                "messages": [{"role": "user", "content": self.prompt}],
                "reasoning_effort": self._get_reasoning_effort(),
                "max_tokens": self.benchmark_cfg.get("max_tokens", 4096),
                "stream": self.streaming,
            }
            # Sampling from the benchmark config — without these the server
            # falls back to its defaults and results drift from the API.
            if self.benchmark_cfg.get("temperature") is not None:
                data["temperature"] = self.benchmark_cfg["temperature"]
            if self.benchmark_cfg.get("top_p") is not None:
                data["top_p"] = self.benchmark_cfg["top_p"]
        else:
            # llama.cpp: Use completions format (no reasoning needed)
            data = {
                "prompt": self.prompt,
                "max_tokens": self.benchmark_cfg.get("max_tokens", 4096),
                "stream": self.streaming,
            }
        
        # Reset metrics for this benchmark run
        self._metrics: dict = {
            "preload_time": None,
            "inference_time": None,
            "generation_time": None,
            "prefill_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "prompt_eval_time": None,
            "eval_time": None,
        }
        self._server_log_metrics = {}
        
        try:
            if self.streaming:
                self._run_streaming(url, data)
            else:
                self._run_standard(url, data)
        except Exception as e:
            self.output_signal.emit(f"Benchmark error: {e}\n")
            raise
    
    def _run_standard(self, url: str, data: dict):
        import urllib.request, urllib.error, json
        
        try:
            start_time = time.time()
            
            data_json = json.dumps(data).encode('utf-8')
            req = urllib.request.Request(url, data=data_json, headers={'Content-Type': 'application/json'})
            
            with urllib.request.urlopen(req, timeout=300) as response:
                self._sock = response.fp.raw._sock  # Store for cancellation unblocking
                try:
                    raw = response.read().decode('utf-8')
                except Exception as e:
                    # Socket was closed by cancel() — exit silently
                    if self._cancelled:
                        return
                    raise
                result = json.loads(raw)

            # Check if cancelled while reading
            if self._cancelled:
                return

            # End-to-end request time: send -> full response read. In
            # non-streaming mode the server sends headers+body only after
            # generation finished, so everything between start_time and here
            # is prefill + generation. Timing from "after urlopen returned"
            # would yield ~0s (body already buffered) and inflate TPS.
            total_time = time.time() - start_time
            
            if 'choices' in result and len(result['choices']) > 0:
                choice = result['choices'][0]
                if self._is_basalt_model():
                    # Basalt /v1/chat/completions: answer in message.content,
                    # thinking separately in message.reasoning_content — there
                    # is no 'text' field (that is the /v1/completions format).
                    msg = choice.get('message') or {}
                    text = msg.get('content') or ''
                    reasoning = msg.get('reasoning_content') or ''
                else:
                    text = choice.get('text', '')
                    reasoning = ''
                cleaned_text = self._clean_text_for_display(text)
                
                # Server-reported timing from llama.cpp's usage field
                usage = result.get('usage', {})
                
                # Try to get timing from JSON response first (llama.cpp may or may not send it)
                prompt_eval_ms = usage.get('prompt_eval_time', 0)
                eval_ms = usage.get('eval_time', 0)
                
                # Basalt sends no eval_time in usage, but a llama.cpp-style
                # `timings` block with exact generation/prefill times.
                # predicted_n counts reasoning+answer tokens — the same set
                # as usage.completion_tokens, so TPS stays consistent.
                timings = result.get('timings') or {}
                if not eval_ms and timings.get('predicted_ms'):
                    eval_ms = float(timings['predicted_ms'])
                if not prompt_eval_ms and timings.get('prompt_ms'):
                    prompt_eval_ms = float(timings['prompt_ms'])
                
                # Determine token count source for logging and metrics
                # First calculate completion_tokens from usage data
                if usage.get('completion_tokens'):
                    completion_tokens = int(usage['completion_tokens'])  # Ensure numeric type
                else:
                    completion_tokens = len(text) // 4 if text else 0

                # Extract total tokens from usage or calculate it
                total_tokens = safe_add_int(usage.get('completion_tokens'), usage.get('prompt_tokens')) if usage else len(text) // 4 if text else 0
                
                # Ensure all timing values are numeric
                prompt_eval_ms = float(prompt_eval_ms or 0)
                eval_ms = float(eval_ms or 0)
                prefill_tokens = int(usage.get('prompt_tokens', 0))
                
                # Calculate generation TPS (completion tokens / eval time)
                # If eval_time not in JSON, server logs will be parsed later and tps updated there
                if eval_ms > 0:
                    tps = completion_tokens / (eval_ms / 1000)
                else:
                    # eval_time missing from JSON (llama.cpp/Basalt send only
                    # token counts in usage) - fall back to end-to-end request
                    # time. That includes prefill, so it slightly UNDERestimates
                    # pure generation TPS; the emitted line is marked [estimated].
                    tps = completion_tokens / total_time if total_time > 0 else 0
                
                # Log values for debugging TPS calculation
                self.output_signal.emit(f"DEBUG: Standard benchmark - completion_tokens={completion_tokens}, eval_ms={eval_ms}, total_time={total_time:.3f}s, tps={tps:.2f}\n")
                
                # Save to _metrics so UI can access it (FIX: was missing!)
                self._metrics["completion_tokens"] = completion_tokens
                self._metrics["total_tokens"] = total_tokens
                self._metrics["prefill_tokens"] = prefill_tokens if prefill_tokens else None
                self._metrics["eval_time"] = eval_ms / 1000 if eval_ms > 0 else None  # Store as seconds or None
                self._metrics["prompt_eval_time"] = prompt_eval_ms / 1000 if prompt_eval_ms > 0 else None
                # Basalt timings: new vs cached prompt tokens (prefill rate must
                # use prompt_n — prompt_ms covers only the newly read tokens)
                if timings.get('prompt_n') is not None:
                    self._metrics["prefill_tokens_new"] = int(timings['prompt_n'])
                if timings.get('cache_n') is not None:
                    self._metrics["cache_tokens"] = int(timings['cache_n'])
                
                # Ensure total_tokens is properly converted to int for display
                total_tokens_int = int(total_tokens) if total_tokens else 0
                
                 # Emit server log metrics in llama.cpp format for parsing in on_benchmark_finished
                # This allows the UI parser to extract accurate TPS from server logs
                self.output_signal.emit("\n[SERVER LOG METRICS]\n")
                
                if prompt_eval_ms and prefill_tokens:
                    pe_tps = (prefill_tokens / (prompt_eval_ms / 1000)) if prompt_eval_ms > 0 else 0
                    pe_per_token = (prompt_eval_ms / prefill_tokens) if prefill_tokens > 0 else 0
                    self.output_signal.emit(f"prompt eval time = {prompt_eval_ms:.2f} ms / {prefill_tokens} tokens ({pe_per_token:.2f} ms per token, {pe_tps:.2f} tokens per second)\n")
                
                # Always emit eval time line (even if estimated) for parsing consistency
                if eval_ms > 0:
                    gen_per_token = (eval_ms / completion_tokens) if completion_tokens > 0 else 0
                    self.output_signal.emit(f"eval time = {eval_ms:.2f} ms / {completion_tokens} tokens ({gen_per_token:.2f} ms per token, {tps:.2f} tokens per second)\n")
                elif completion_tokens and total_time > 0:
                    # eval_ms not available - estimate from end-to-end request time
                    gen_time = total_time * 1000
                    gen_per_token = gen_time / completion_tokens
                    self.output_signal.emit(f"eval time = {gen_time:.2f} ms / {completion_tokens} tokens ({gen_per_token:.2f} ms per token, {tps:.2f} tokens per second) [estimated]\n")
                
                if total_time > 0 and total_tokens_int:
                    total_ms = total_time * 1000
                    total_per_token = total_ms / total_tokens_int
                    self.output_signal.emit(f"total time = {total_ms:.2f} ms / {total_tokens_int} tokens\n")
                
                # Emit detailed metrics to UI - format like llama.cpp output
                self.output_signal.emit(f"\n[DETAILED BENCHMARK METRICS]\n")

                if eval_ms and completion_tokens:
                    gen_per_token = eval_ms / completion_tokens
                    self.output_signal.emit(f"✓ Generation time:    {eval_ms/1000:.3f}s / {completion_tokens} tokens ({gen_per_token:.2f} ms/token, {tps:.2f} TPS)")
                elif completion_tokens and total_time > 0:
                    # eval_ms missing from JSON - estimate from end-to-end request time
                    gen_per_token = (total_time * 1000) / completion_tokens
                    self.output_signal.emit(f"✓ Generation time:    {total_time:.3f}s / {completion_tokens} tokens ({gen_per_token:.2f} ms/token, {tps:.2f} TPS) [estimated]")
                
                if total_tokens_int and total_time > 0:
                    avg_time = (total_time * 1000) / total_tokens_int
                    tps_total = total_tokens_int / total_time
                    self.output_signal.emit(f"✓ Total time:         {total_time:.3f}s / {total_tokens_int} tokens ({avg_time:.2f} ms/token, {tps_total:.2f} TPS)\n")
                
                if reasoning:
                    self.output_signal.emit(f"\n[REASONING]\n{reasoning}\n")
                self.output_signal.emit(cleaned_text)
                # Ensure numeric types before emitting signal
                self.finished_signal.emit(float(tps), int(completion_tokens))
            else:
                self.output_signal.emit("No choices in response\n")
                self.finished_signal.emit(0, 0)
                
        except urllib.error.URLError as e:
            self.output_signal.emit(f"Network error: {e}\n")
            self.finished_signal.emit(0, 0)
        except Exception as e:
            self.output_signal.emit(f"Error: {e}\n")
            self.finished_signal.emit(0, 0)
    
    def _run_streaming(self, url: str, data: dict):
        import http.client
        from urllib.parse import urlparse
        
        try:
            request_start = time.time()
            token_count = 0
            last_token_time = request_start
            first_token_time = None
            
            # Parse URL for http.client
            parsed = urlparse(url)
            host = parsed.hostname
            port = parsed.port or (443 if parsed.scheme == 'https' else 80)
            
            data_json = json.dumps(data).encode('utf-8')
            
            # Use http.client for reliable socket access
            conn = http.client.HTTPConnection(host, port, timeout=None)
            self._conn = conn  # Store for cancellation
            
            conn.request("POST", parsed.path, body=data_json, headers={'Content-Type': 'application/json'})
            # Python >= 3.14: getresponse() macht den Socket unabhängig von der
            # Connection — conn.sock ist danach None. VORHER sichern: select()
            # und cancel() (Socket-Shutdown) brauchen den fd.
            self._sock = conn.sock
            if self._sock is None:
                raise RuntimeError("no socket available for streaming (cancellation impossible)")
            response = conn.getresponse()
            
            # Hier KEIN Socket-Timeout setzen: ein Timeout innerhalb eines
            # gepufferten Reads vergiftet den http.client-Reader dauerhaft
            # ("cannot read from timed out object"). Warten passiert über
            # select(); Abbruch über cancel(), das den Socket schliesst und
            # damit den blockierten Read unten unterbricht.
            
            buffer = b""
            data_line = None  # Track last parsed JSON line for [DONE] detection
            last_chunk_elapsed = None  # elapsed time of the last text chunk
            stream_usage = None  # server usage block from the final chunk
            stream_timings = None  # Basalt: llama.cpp-style timings on the final chunk
            reasoning_started = False  # [REASONING] header emitted once
            
            while True:
                if self._cancelled:
                    break
                
                # Use select() to check if socket has data or is closed
                try:
                    readable, _, errored = select.select([self._sock], [], [self._sock], 0.5)
                except (OSError, ValueError):
                    # Socket wurde von cancel() geschlossen — ruhig beenden
                    break
                
                # Check for errors first
                if errored:
                    self.output_signal.emit("Warning: Socket error during streaming\n")
                    break
                
                if not readable:
                    # No data available in 0.5s - check for cancellation
                    continue
                
                # SSE ist zeilenbasiert: readline() liefert, sobald ein
                # ganzer Frame eintrifft. response.read(8192) würde auf
                # 8192 Bytes warten und die Live-Ausgabe blockieren.
                try:
                    chunk = response.readline()
                except Exception:
                    if self._cancelled:
                        break
                    raise
                
                if not chunk:
                    break
                
                buffer += chunk
                # Process complete lines from buffer
                while b'\n' in buffer:
                    line, buffer = buffer.split(b'\n', 1)
                    line_str = line.decode('utf-8').strip()
                    
                    if not line_str or not line_str.startswith('data:'):
                        continue
                    
                    data_line = line_str[5:].strip()
                    if data_line == '[DONE]':
                        break
                    
                    try:
                        json_data = json.loads(data_line)
                        
                        # Capture server usage: llama.cpp and Basalt both put it
                        # TOP-LEVEL on the final chunk (which has empty text),
                        # so this must run for every chunk, not just text ones.
                        chunk_usage = json_data.get('usage')
                        if chunk_usage:
                            stream_usage = chunk_usage
                        chunk_timings = json_data.get('timings')
                        if chunk_timings:
                            stream_timings = chunk_timings
                        
                        choice = (json_data.get('choices') or [{}])[0]
                        if self._is_basalt_model():
                            # Basalt streams chat deltas: content = answer,
                            # reasoning_content = thinking. No 'text' field.
                            delta = choice.get('delta') or {}
                            text = delta.get('content') or ''
                            reasoning = delta.get('reasoning_content') or ''
                        else:
                            text = choice.get('text', '')
                            reasoning = ''
                        
                        if text or reasoning:
                            # Generation window: first -> last generated chunk.
                            # Reasoning deltas count as generation activity.
                            now_elapsed = time.time() - request_start
                            if first_token_time is None:
                                first_token_time = now_elapsed  # prefill/TTFT ended
                            last_chunk_elapsed = now_elapsed
                            
                            # Accumulate full response text to count tokens correctly at the end
                            self._stream_buffer += text + reasoning
                            cleaned = self._clean_text_for_display(text)
                            cleaned_reasoning = self._clean_text_for_display(reasoning)
                            
                            # Update token count for progress bar (4 chars ≈ 1 token)
                            estimated_tokens = len(self._stream_buffer) // 4
                            self.token_update_signal.emit(estimated_tokens)
                            
                            now = time.time()
                            if now - last_token_time >= 0.5:
                                self.status_signal.emit("[Streaming...]")
                                last_token_time = now
                            
                            # Emit cleaned chunks for live viewing
                            if reasoning and not reasoning_started:
                                self.output_signal.emit("\n[REASONING]\n")
                                reasoning_started = True
                            if cleaned_reasoning:
                                self.output_signal.emit(cleaned_reasoning)
                            if cleaned:
                                self.output_signal.emit(cleaned)
                    except json.JSONDecodeError:
                        continue
                    
                    if data_line == '[DONE]':
                        break
            
            # After streaming loop
            inference_end = time.time() - request_start
            
            if self._stream_buffer:
                # Accumulate final full text for counting
                full_text = self._stream_buffer
                self._stream_buffer = ""
            else:
                full_text = ""
            
            # Token count: server-reported completion_tokens preferred,
            # char-based heuristic (len // 4) only as fallback.
            if stream_usage and stream_usage.get('completion_tokens'):
                token_count = int(stream_usage['completion_tokens'])
            else:
                token_count = len(full_text) // 4 if full_text else 0
            
            # Generation time = window from first to last generated chunk
            # (excludes prefill). Fall back to full inference time when the
            # window is unavailable or degenerate (e.g. a single chunk).
            if (first_token_time is not None and last_chunk_elapsed is not None
                    and last_chunk_elapsed > first_token_time):
                generation_time = last_chunk_elapsed - first_token_time
            else:
                generation_time = inference_end
            
            tps = token_count / generation_time if generation_time > 0 else 0
            
            # Server-provided usage metrics. llama.cpp/Basalt send token counts
            # only, but honour timing fields if a future server provides them —
            # server eval_time is authoritative when present.
            if stream_usage:
                if stream_usage.get('prompt_tokens'):
                    self._metrics["prefill_tokens"] = int(stream_usage['prompt_tokens'])
                if stream_usage.get('prompt_eval_time'):
                    self._metrics["prompt_eval_time"] = float(stream_usage['prompt_eval_time']) / 1000
                if stream_usage.get('eval_time'):
                    server_eval_s = float(stream_usage['eval_time']) / 1000
                    if server_eval_s > 0:
                        self._metrics["eval_time"] = server_eval_s
                        generation_time = server_eval_s
                        tps = token_count / generation_time if generation_time > 0 else 0
            
            # Basalt sends no eval_time in usage, but the final chunk carries a
            # llama.cpp-style `timings` block with exact generation/prefill
            # times — more accurate than the first->last chunk window.
            if stream_timings and not (stream_usage and stream_usage.get('eval_time')):
                if stream_timings.get('predicted_ms'):
                    server_eval_s = float(stream_timings['predicted_ms']) / 1000
                    if server_eval_s > 0:
                        self._metrics["eval_time"] = server_eval_s
                        generation_time = server_eval_s
                        tps = token_count / generation_time if generation_time > 0 else 0
                if stream_timings.get('prompt_ms') and not (stream_usage and stream_usage.get('prompt_eval_time')):
                    self._metrics["prompt_eval_time"] = float(stream_timings['prompt_ms']) / 1000
            
            # Update metrics
            self._metrics.update({
                "preload_time": first_token_time,
                "inference_time": inference_end,
                "generation_time": generation_time,
                "completion_tokens": token_count,
                "total_tokens": (self._metrics["prefill_tokens"] or 0) + token_count,
            })
            
                        # Emit output JSON with total_tokens and prefill_tokens for Basalt mode
            output_json = {
                "total_tokens": self._metrics.get("total_tokens", 0),
                "prefill_tokens": self._metrics.get("prefill_tokens", 0),
                "completion_tokens": self._metrics.get("completion_tokens", 0),
                "generation_time": self._metrics.get("generation_time", 0),
                "tps": tps
            }
            self.output_signal.emit(f"\n[OUTPUT JSON]\n{json.dumps(output_json, indent=2)}\n")
            
            self.status_signal.emit(f"Completed: {token_count} tokens, TPS: {tps:.2f}")
            # Ensure numeric types before emitting signal
            self.finished_signal.emit(float(tps), int(token_count))
            
        except http.client.HTTPException as e:
            if not self._cancelled:
                self.output_signal.emit(f"Network error: {e}\n")
            self.finished_signal.emit(0, 0)
        except Exception as e:
            if not self._cancelled:
                self.output_signal.emit(f"Error: {e}\n")
            self._metrics["total_time"] = self._server_log_metrics.get('total_time_ms') / 1000 if self._server_log_metrics.get('total_time_ms') else None
            # Finished-Signal auch im Fehlerpfad — sonst bleibt die UI
            # dauerhaft im Benchmark-Zustand hängen.
            self.finished_signal.emit(0, 0)

        # Update completion_tokens and total_tokens from server logs
        if self._server_log_metrics.get('gen_tokens'):
            self._metrics["completion_tokens"] = self._server_log_metrics['gen_tokens']
        
        if self._server_log_metrics.get('total_tokens'):
            self._metrics["total_tokens"] = self._server_log_metrics['total_tokens']
