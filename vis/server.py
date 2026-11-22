"""
HTTP server of the PQN web visualization (Python standard library only, no extra dependencies).

Pages:   /pqn  (PQN Algorithm)   /live  (Live Training & Results)
API:     GET  /api/config
         POST /api/vis/reset           -> new Vis_PQN generator, returns its meta data
         POST /api/vis/next            -> next datablock of the generator
         GET  /api/vis/render?ep=&t=&env=  -> PNG of a rendered state
         GET  /api/live/runs           -> saved + live runs (incl. data)
         POST /api/live/start          -> start a training run in a separate process
         GET  /api/live/poll?id=&since= -> new results of a live run
"""
import json
import mimetypes
import os
import sys
import threading
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import config
from .live_manager import LiveManager
from .vis_session import VisSession

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
PAGES = {"/pqn": "pqn.html", "/live": "live.html"}
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("font/woff2", ".woff2")


def public_config():
    return {
        "pqn": {
            "layout": config.LAYOUT,
            "animation_ms": config.ANIMATION_MS,
            "timelapse": config.TIMELAPSE,
            "citation": config.CITATION,
            "algorithm_title": config.ALGORITHM_TITLE,
            "algorithm_lines": [[indent, text] for indent, text in config.ALGORITHM_LINES],
            "algorithm_highlight": config.ALGORITHM_HIGHLIGHT,
            "lambda_formula": config.LAMBDA_FORMULA,
            "training_formula": config.TRAINING_FORMULA,
        },
        "live": {
            "sliders": config.SLIDERS,
            "switches": config.SWITCHES,
            "std_opacity": config.STD_OPACITY,
            "palette": config.PALETTE,
            "poll_interval_ms": config.POLL_INTERVAL_MS,
        },
    }


class App:
    def __init__(self, root):
        self.root = root
        self.vis = VisSession()
        self.live = LiveManager(root)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "PQNVis/1.0"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # Keep the console quiet, errors are printed explicitly
            pass

        # ------------------------------------------------------------------------------------------------- helpers
        def _send(self, status, body: bytes, ctype, extra=None):
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, obj, status=200):
            body = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self._send(status, body, "application/json; charset=utf-8", {"Cache-Control": "no-store"})

        def _error(self, status, message, trace=None):
            self._json({"error": message, "trace": trace}, status)

        def _body(self):
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            try:
                return json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except ValueError:
                return {}

        def _static(self, rel):
            path = os.path.normpath(os.path.join(STATIC_DIR, rel))
            if not path.startswith(STATIC_DIR + os.sep) or not os.path.isfile(path):
                return self._error(404, "Not found")
            with open(path, "rb") as f:
                body = f.read()
            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
            if ctype.startswith("text/"):
                ctype += "; charset=utf-8"
            cache = "max-age=86400" if "/vendor/" in path else "no-cache"
            self._send(200, body, ctype, {"Cache-Control": cache})

        def _run(self, fn):
            try:
                fn()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:  # Report errors to the page instead of crashing the request
                trace = traceback.format_exc()
                print(trace, file=sys.stderr)
                try:
                    self._error(500, f"{type(exc).__name__}: {exc}", trace)
                except Exception:
                    pass

        # ---------------------------------------------------------------------------------------------- routing
        def do_HEAD(self):
            self.do_GET()

        def do_GET(self):
            self._run(self._get)

        def do_POST(self):
            self._run(self._post)

        def _get(self):
            url = urllib.parse.urlparse(self.path)
            path, query = url.path, urllib.parse.parse_qs(url.query)
            if path in ("/", "/index.html"):
                self.send_response(302)
                self.send_header("Location", "/pqn")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if path in PAGES:
                return self._static(PAGES[path])
            if path.startswith("/static/"):
                return self._static(urllib.parse.unquote(path[len("/static/"):]))
            if path == "/favicon.ico":
                return self._static("favicon.svg")
            if path == "/api/config":
                return self._json(public_config())
            if path == "/api/vis/render":
                try:
                    ep, t, env = (int(query[k][0]) for k in ("ep", "t", "env"))
                except (KeyError, ValueError):
                    return self._error(400, "ep, t and env are required")
                png = app.vis.render_png(ep, t, env)
                if png is None:
                    return self._error(404, "Frame not available (anymore)")
                return self._send(200, png, "image/png", {"Cache-Control": "max-age=3600"})
            if path == "/api/live/runs":
                return self._json(app.live.all_runs())
            if path == "/api/live/poll":
                run_id = query.get("id", [""])[0]
                since = int(query.get("since", ["0"])[0])
                try:
                    return self._json(app.live.poll(run_id, since))
                except KeyError:
                    return self._error(404, f"Unknown run {run_id}")
            return self._error(404, "Not found")

        def _post(self):
            path = urllib.parse.urlparse(self.path).path
            body = self._body()
            if path == "/api/vis/reset":
                return self._json(app.vis.reset())
            if path == "/api/vis/next":
                return self._json(app.vis.next_block())
            if path == "/api/live/start":
                try:
                    return self._json(app.live.start(body))
                except RuntimeError as exc:
                    return self._error(409, str(exc))
            return self._error(404, "Not found")

    return Handler


def run_server(root: str, host=None, port=None, open_browser=None):
    host = config.HOST if host is None else host
    port = config.PORT if port is None else port
    open_browser = config.OPEN_BROWSER if open_browser is None else open_browser

    app = App(root)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.daemon_threads = True
    url = f"http://localhost:{port}/pqn"
    print(f"PQN visualization running on {url}  (listening on {host}:{port}, Ctrl+C to stop)")
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ...")
    finally:
        app.live.shutdown()
        server.server_close()
