"""Small local inference server. Requests stay on this machine."""

import argparse
import json
import shutil
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from engine import GR3
from policy import ROOT


class Handler(BaseHTTPRequestHandler):
    def reply(self, value, status=200, kind="application/json"):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/architecture.svg", "/gr3/architecture.svg"):
            return self.reply(
                (ROOT / "architecture.svg").read_bytes(), kind="image/svg+xml"
            )
        if path in ("/", "/gr3/"):
            return self.reply(
                (ROOT / "index.html").read_bytes(), kind="text/html; charset=utf-8"
            )
        if path in ("/gr3.zip", "/gr3/gr3.zip") and (ROOT / "gr3.zip").exists():
            bundle = ROOT / "gr3.zip"
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="GR-3.zip"')
            self.send_header("Content-Length", str(bundle.stat().st_size))
            self.end_headers()
            with bundle.open("rb") as f:
                shutil.copyfileobj(f, self.wfile)
            return
        if path in ("/info", "/gr3/info"):
            return self.reply({"download": (ROOT / "gr3.zip").exists()})
        return self.send_error(404)

    def do_POST(self):
        if self.path not in ("/ask", "/gr3/ask"):
            return self.send_error(404)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if (
                not 0 < n <= 32768
                or self.headers.get_content_type() != "application/json"
            ):
                return self.reply({"error": "Expected a short JSON request."}, 400)
            data = json.loads(self.rfile.read(n))
            with self.server.lock:
                result = self.server.gr3.ask(data["passage"], data["question"])
            self.reply(result)
        except RuntimeError:
            self.reply(
                {"error": "Inference could not finish. Please simplify the passage."},
                422,
            )
        except (KeyError, TypeError, ValueError) as err:
            self.reply({"error": str(err)}, 400)

    def log_message(self, *args):
        pass


def serve(host, port, handler=Handler):
    torch.set_num_threads(2)
    model = GR3()
    with ThreadingHTTPServer((host, port), handler) as server:
        server.lock = threading.Lock()
        server.gr3 = model
        print(f"GR-3 running on port {port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=3000)
    args = p.parse_args()
    serve(args.host, args.port)
