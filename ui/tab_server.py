"""Tiny local HTTP server for the tab-sync web view.

QWebEngineView can load local files directly, but alphaTab's internal
resource loading (fonts, and fetching a GP file by URL) is friendlier to a
real http:// origin than to file:// -- so this serves `ui/tab_view/`'s
static assets plus one dynamic endpoint, `/gp-file`, that always returns
whatever Guitar Pro file is currently loaded in the app. Runs in a daemon
thread on 127.0.0.1 with an OS-assigned port; never reachable from outside
the machine.
"""

import threading
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

TAB_VIEW_DIR = Path(__file__).parent / "tab_view"


class _Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, gp_path_holder: dict, **kwargs):
        self._gp_path_holder = gp_path_holder
        super().__init__(*args, **kwargs)

    def log_message(self, format, *args):  # noqa: A002 -- matches base signature
        pass  # keep this server quiet; it's an internal implementation detail

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/gp-file":
            self._serve_gp_file()
            return
        self._serve_static(path)

    def _serve_gp_file(self):
        gp_path = self._gp_path_holder.get("path")
        if gp_path is None or not Path(gp_path).exists():
            self.send_response(404)
            self.end_headers()
            return
        data = Path(gp_path).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _serve_static(self, path: str):
        if path == "/":
            path = "/index.html"
        target = (TAB_VIEW_DIR / path.lstrip("/")).resolve()
        if TAB_VIEW_DIR.resolve() not in target.parents and target != TAB_VIEW_DIR.resolve():
            self.send_response(403)
            self.end_headers()
            return
        if not target.is_file():
            self.send_response(404)
            self.end_headers()
            return

        content_type = {
            ".html": "text/html",
            ".js": "application/javascript",
            ".woff": "font/woff",
            ".woff2": "font/woff2",
        }.get(target.suffix, "application/octet-stream")

        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class TabServer:
    """Starts once per app session; `set_gp_path` swaps the served file."""

    def __init__(self):
        self._gp_path_holder: dict = {"path": None}
        handler = partial(_Handler, gp_path_holder=self._gp_path_holder)
        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def port(self) -> int:
        return self._httpd.server_port

    def set_gp_path(self, path: Path):
        self._gp_path_holder["path"] = path

    def shutdown(self):
        self._httpd.shutdown()
