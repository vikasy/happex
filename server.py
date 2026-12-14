"""
Happex Chat Server
======================
A lightweight web server that serves the chat UI and proxies
requests through the HybridRouter (Ollama → Claude → ChatGPT).

Usage:
    python3 server.py                  # Start on port 8585
    python3 server.py --port 9000      # Custom port

POST /api/chat/batch accepts {"requests": [{"prompt": "...", "mode": "local"}]}.
Each item uses normal chat routing and receives its own result or error.
The default allows two active jobs and eight total jobs, including queued work.
"""

import os
import sys
import json
import argparse
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Add parent dir so we can import router
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from router import HybridRouter, TaskType, Provider

# Global router instance
router = None


class ChatQueueFull(Exception):
    pass


class ChatJobs:
    """Bound the number of active and waiting model jobs."""

    def __init__(self, workers, max_jobs):
        self.executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="happex")
        self.max_jobs = max_jobs
        self.available = max_jobs
        self.lock = threading.Lock()

    def submit(self, requests):
        count = len(requests)
        with self.lock:
            if count > self.available:
                raise ChatQueueFull("Chat queue is full. Try again shortly.")
            self.available -= count
        futures = []
        try:
            for request in requests:
                future = self.executor.submit(run_chat, request)
                futures.append(future)
                future.add_done_callback(self.release_slot)
        except RuntimeError:
            with self.lock:
                self.available += count - len(futures)
            raise
        return futures

    def release_slot(self, _future):
        with self.lock:
            self.available += 1


def parse_chat(body):
    if not isinstance(body, dict):
        raise ValueError("Each chat request must be an object")
    prompt = body.get("prompt", "")
    system = body.get("system", "")
    mode = body.get("mode", "auto")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("No prompt provided")
    if not isinstance(system, str):
        raise ValueError("System prompt must be text")
    cloud_round_limit = body.get("cloud_round_limit")
    if cloud_round_limit is not None and (type(cloud_round_limit) is not int or cloud_round_limit < 0):
        raise ValueError("Cloud round limit must be a nonnegative integer")
    return prompt, system, mode, cloud_round_limit


def run_chat(request):
    prompt, system, mode, cloud_round_limit = request
    if mode == "code":
        system = (
            "You are an expert software engineer. Write clean, production-ready "
            "code with proper error handling, types, and documentation."
        )
    elif mode == "write":
        system = "You are an expert writer. Produce clear, polished, well-structured content."
    return router.run(prompt, system=system, local_only=mode == "local",
                      cloud_round_limit=cloud_round_limit)


def chat_result(result, *, include_tokens=True):
    steps = []
    for step in result.steps:
        data = {
            "provider": step.provider.value,
            "model": step.model,
            "quality": step.quality_score,
            "latency_ms": step.latency_ms,
            "cost": step.cost_usd,
        }
        if include_tokens:
            data.update(tokens_in=step.tokens_in, tokens_out=step.tokens_out)
        steps.append(data)
    return {
        "response": result.final_response,
        "task_type": result.task_type.value,
        "steps": steps,
        "total_cost": result.total_cost_usd,
        "total_latency_ms": result.total_latency_ms,
        "final_quality": result.final_quality,
        "graduated": result.graduated_to_cloud,
        "cloud_judge_calls": result.cloud_judge_calls,
        "cloud_judge_cost": result.cloud_judge_cost_usd,
    }


class ChatHandler(SimpleHTTPRequestHandler):
    """Handles both static files and API endpoints."""

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/" or parsed.path == "/index.html":
            self._serve_file("ui.html", "text/html")
        elif parsed.path == "/assets/happex-logo.svg":
            self._serve_file("assets/happex-logo.svg", "image/svg+xml")
        elif parsed.path == "/api/cost":
            self._handle_cost()
        elif parsed.path == "/api/usage":
            self._handle_usage(download=False)
        elif parsed.path == "/api/usage/export":
            self._handle_usage(download=True)
        elif parsed.path == "/api/routing/stats":
            self._json_response(router.routing_report())
        elif parsed.path == "/api/routing/export":
            path = router.cost_log_path.with_name("routing_history.jsonl")
            with router._cost_lock:
                data = path.read_bytes() if path.exists() else b""
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Disposition", 'attachment; filename="happex-routing.jsonl"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
        elif parsed.path == "/api/models":
            self._handle_models()
        elif parsed.path == "/api/config":
            self._handle_get_config()
        elif parsed.path == "/api/health":
            self._json_response({"status": "ok", "ollama": self._check_ollama()})
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)

        if parsed.path == "/api/chat":
            self._handle_chat()
        elif parsed.path == "/api/chat/stream":
            self._handle_chat_stream()
        elif parsed.path == "/api/chat/batch":
            self._handle_chat_batch()
        elif parsed.path == "/api/config":
            self._handle_update_config()
        else:
            self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(200)
        self._cors_headers()
        self.end_headers()

    # --- API Handlers ---

    def _handle_chat(self):
        try:
            request = parse_chat(self._read_body())
            future, = self.server.chat_jobs.submit([request])
        except ValueError as e:
            self._json_response({"error": str(e)}, 400)
            return
        except ChatQueueFull as e:
            self._json_response({"error": str(e)}, 503)
            return
        try:
            self._json_response(chat_result(future.result()))
        except ConnectionError as e:
            self._json_response({"error": f"Ollama not running: {e}"}, 503)
        except RuntimeError as e:
            self._json_response({"error": f"Budget exceeded: {e}"}, 429)
        except Exception as e:
            self._json_response({"error": str(e)}, 500)

    def _handle_chat_batch(self):
        """Run independent chat jobs and preserve input order in the response."""
        try:
            body = self._read_body()
            items = body.get("requests") if isinstance(body, dict) else None
            if not isinstance(items, list) or not 1 <= len(items) <= self.server.chat_jobs.max_jobs:
                raise ValueError(f"Provide 1–{self.server.chat_jobs.max_jobs} requests")
            futures = self.server.chat_jobs.submit([parse_chat(item) for item in items])
        except ValueError as e:
            self._json_response({"error": str(e)}, 400)
            return
        except ChatQueueFull as e:
            self._json_response({"error": str(e)}, 503)
            return

        results = []
        for future in futures:
            try:
                results.append(chat_result(future.result()))
            except Exception as e:
                results.append({"error": str(e)})
        self._json_response({"results": results})

    def _handle_chat_stream(self):
        """Stream responses using Server-Sent Events."""
        try:
            request = parse_chat(self._read_body())
            future, = self.server.chat_jobs.submit([request])
        except ValueError as e:
            self._json_response({"error": str(e)}, 400)
            return
        except ChatQueueFull as e:
            self._json_response({"error": str(e)}, 503)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.close_connection = True
        self._cors_headers()
        self.end_headers()

        def send_event(event_type, data):
            msg = f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
            self.wfile.write(msg.encode())
            self.wfile.flush()

        try:
            send_event("status", {"phase": "ollama", "message": "Generating with Ollama..."})

            result = future.result()

            providers = [s.provider.value for s in result.steps if s.provider != Provider.OLLAMA]
            if providers:
                send_event("status", {
                    "phase": "cloud",
                    "message": f"Refining with {', '.join(providers)}..."
                })

            send_event("complete", chat_result(result, include_tokens=False))

        except (BrokenPipeError, ConnectionResetError):
            future.cancel()
        except Exception as e:
            send_event("error", {"message": str(e)})

    def _handle_cost(self):
        report = router.cost_report()
        daily_spend = router._get_daily_spend()
        budget = router.daily_budget
        self._json_response({
            "report": report,
            "daily_spend": daily_spend,
            "daily_budget": budget,
            "percent_used": (daily_spend / budget * 100) if budget > 0 else 0,
        })

    def _handle_usage(self, *, download):
        try:
            usage = router.save_usage_snapshot()
        except OSError:
            self._json_response({"error": "Could not save the local usage snapshot"}, 500)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        if download:
            self.send_header("Content-Disposition", 'attachment; filename="happex-usage.json"')
        self.end_headers()
        self.wfile.write(json.dumps(usage, indent=2).encode("utf-8"))

    def _handle_models(self):
        """List available Ollama models."""
        try:
            import requests as req
            base_url = router.config.get("ollama", {}).get("base_url", "http://localhost:11434")
            resp = req.get(f"{base_url}/api/tags", timeout=5)
            models = resp.json().get("models", [])
            self._json_response({
                "models": [{"name": m["name"], "size": m.get("size", 0)} for m in models]
            })
        except Exception:
            self._json_response({"models": []})

    def _handle_get_config(self):
        cfg = router.routing_settings()
        self._json_response({
            "quality_threshold": cfg.get("quality_threshold", 0.8),
            "cloud_strategy": cfg.get("cloud_strategy", "round_robin"),
            "max_cloud_rounds": cfg.get("max_cloud_rounds", 3),
            "daily_budget": router.config.get("cost", {}).get("daily_budget", 5.0),
        })

    def _handle_update_config(self):
        try:
            body = self._read_body()
            if not isinstance(body, dict):
                raise ValueError("Configuration must be an object")
            settings = {}
            if "quality_threshold" in body:
                value = float(body["quality_threshold"])
                if not 0 <= value <= 1:
                    raise ValueError("Quality threshold must be between 0 and 1")
                settings["quality_threshold"] = value
            if "cloud_strategy" in body:
                value = body["cloud_strategy"]
                if value not in ("preferred", "round_robin", "best_of", "specialize"):
                    raise ValueError("Unknown cloud strategy")
                settings["cloud_strategy"] = value
            if "max_cloud_rounds" in body:
                value = int(body["max_cloud_rounds"])
                if value < 0:
                    raise ValueError("Cloud rounds cannot be negative")
                settings["max_cloud_rounds"] = value
        except (ValueError, TypeError, OverflowError) as e:
            self._json_response({"error": str(e)}, 400)
            return
        router.update_routing(settings)
        self._json_response({"status": "updated"})

    # --- Helpers ---

    def _check_ollama(self):
        try:
            import requests as req
            base_url = router.config.get("ollama", {}).get("base_url", "http://localhost:11434")
            resp = req.get(f"{base_url}/api/tags", timeout=3)
            return resp.status_code == 200
        except Exception:
            return False

    def _read_body(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        return json.loads(body) if body else {}

    def _json_response(self, data, status=200):
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(json.dumps(data).encode())

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _serve_file(self, filename, content_type):
        filepath = Path(__file__).parent / filename
        if filepath.exists():
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.end_headers()
            self.wfile.write(filepath.read_bytes())
        else:
            self.send_error(404, f"{filename} not found")

    def log_message(self, format, *args):
        # Quieter logging — only log API calls, not static files
        if "/api/" in (args[0] if args else ""):
            super().log_message(format, *args)


def main():
    global router

    parser = argparse.ArgumentParser(description="Happex Chat Server")
    parser.add_argument("--port", type=int, default=8585)
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-jobs", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= args.max_jobs:
        parser.error("--max-jobs must be at least --workers, and --workers must be positive")

    router = HybridRouter(config_path=args.config)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), ChatHandler)
    server.chat_jobs = ChatJobs(args.workers, args.max_jobs)
    print(f"\n  ✨ Happex Chat running at http://localhost:{args.port}")
    print(f"  📡 Ollama: {router.config.get('ollama', {}).get('base_url', 'http://localhost:11434')}")
    print(f"  🎯 Quality threshold: {router.config.get('routing', {}).get('quality_threshold', 0.8):.0%}")
    print(f"  💰 Daily budget: ${router.config.get('cost', {}).get('daily_budget', 5.0):.2f}")
    print(f"\n  Press Ctrl+C to stop\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n  Shutting down...")
    finally:
        server.server_close()
        server.chat_jobs.executor.shutdown(cancel_futures=True)
        router.close()


if __name__ == "__main__":
    main()
