"""Local web server for the lab. Standard library only.

  python -m uplift.server
"""
from __future__ import annotations

import argparse
import json
import threading
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .data import SCENARIOS
from .experiment import plain, run_scenario

HERE = Path(__file__).resolve().parent
STATIC, RESULTS = HERE / "static", HERE.parent / "results"
SIZES = (2000, 8000, 32_000)
MAX_SEED = 9999
TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript"}
one_at_a_time = threading.Lock()


class BadRequest(ValueError):
    pass


def options() -> dict:
    return {"sizes": SIZES, "max_seed": MAX_SEED, "scenarios": [
        {"id": key, "title": s.title, "lesson": s.lesson, "randomised": s.randomised} for key, s in SCENARIOS.items()]}


@lru_cache(maxsize=64)
def run(scenario: str, n: int, seed: int) -> dict:
    with one_at_a_time:
        return plain(run_scenario(scenario, n, seed))


def run_from_query(query: dict) -> dict:
    scenario = query.get("scenario", [""])[0]
    if scenario not in SCENARIOS:
        raise BadRequest("Unknown scenario.")
    try:
        n, seed = int(query["n"][0]), int(query["seed"][0])
    except (KeyError, ValueError):
        raise BadRequest("n and seed must be whole numbers.") from None
    if n not in SIZES or not 0 <= seed <= MAX_SEED:
        raise BadRequest(f"n must be one of {SIZES} and seed between 0 and {MAX_SEED}.")
    return run(scenario, n, seed)


def saved(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


ROUTES = {
    "/api/options": lambda query: options(),
    "/api/run": run_from_query,
    "/api/hillstrom": lambda query: saved("hillstrom"),
    "/api/benchmark": lambda query: saved("benchmark"),
}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path in ROUTES:
            try:
                self.reply_json(200, ROUTES[url.path](parse_qs(url.query)))
            except BadRequest as problem:
                self.reply_json(400, {"error": str(problem)})
            return
        file = STATIC / (url.path.lstrip("/") or "index.html")
        if file.parent != STATIC or file.suffix not in TYPES or not file.is_file():
            self.reply_json(404, {"error": "Not found."})
            return
        self.reply(200, TYPES[file.suffix], file.read_bytes())

    def reply_json(self, status: int, body: dict) -> None:
        self.reply(status, "application/json", json.dumps(body).encode())

    def reply(self, status: int, kind: str, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


def start(port: int = 0) -> ThreadingHTTPServer:
    """Port 0 picks a free one. The socket is already listening when this returns."""
    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Open Uplift Lab in your browser.")
    parser.add_argument("--port", type=int, default=0, help="default: any free port")
    parser.add_argument("--no-open", action="store_true", help="do not open a browser")
    args = parser.parse_args()
    server = start(args.port)
    link = f"http://127.0.0.1:{server.server_port}/"
    print(f"Uplift Lab is running at {link}  (Ctrl+C to stop)", flush=True)
    if not args.no_open:
        webbrowser.open(link)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
