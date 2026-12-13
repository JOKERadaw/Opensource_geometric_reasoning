"""Private demo. Only serves the named bundles, metrics, and one inference route."""

import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import torch

from gr1 import load
from predict import predict

ROOT = Path(__file__).resolve().parent
LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    def send(self, body, kind="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            return self.send(
                (ROOT / "index.html").read_bytes(), "text/html; charset=utf-8"
            )
        if path == "/metrics":
            values = {}
            for name in ("geo", "plain"):
                f = ROOT / name / "evaluation.json"
                if f.is_file():
                    values[name] = json.loads(f.read_text())
            values["downloads"] = [
                s
                for s in ("gr1", "source", "control")
                if (ROOT / (s + ".zip")).exists()
            ]
            return self.send(json.dumps(values).encode())
        if path in ("/gr1.zip", "/source.zip", "/control.zip"):
            f = ROOT / path[1:]
            if f.is_file():
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{f.name}"'
                )
                self.send_header("Content-Length", str(f.stat().st_size))
                self.end_headers()
                with f.open("rb") as stream:
                    shutil.copyfileobj(stream, self.wfile)
                return
        self.send_error(404)

    def do_POST(self):
        if self.path != "/predict":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < length <= 20000
                or self.headers.get_content_type() != "application/json"
            ):
                return self.send_error(400)
            data = json.loads(self.rfile.read(length))
            with LOCK:
                results = {
                    key: predict(
                        net, data["text"], data["query"], int(data["depth"]), ops
                    )
                    for key, (net, ops) in networks.items()
                }
            self.send(json.dumps(results).encode())
        except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as err:
            self.send(json.dumps({"error": str(err)}).encode(), code=400)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=3000)
    args = parser.parse_args()
    torch.set_num_threads(2)
    networks = {}
    for key in ["geo", "plain"]:
        ckpt = ROOT / key / "model.pt"
        if ckpt.exists():
            net = load(ckpt)
            with torch.inference_mode():
                networks[key] = (net, net.operators())
    if "geo" not in networks:
        raise FileNotFoundError("Expected geo/model.pt")
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
