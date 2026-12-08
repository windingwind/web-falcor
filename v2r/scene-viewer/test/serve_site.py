"""A478 test only: static site root + /v2r/scene-viewer/api/* proxied to the comment server (mimics tailscale serve)."""
import sys
import urllib.request
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

root, port, api = sys.argv[1], int(sys.argv[2]), sys.argv[3]
PREFIX = '/v2r/scene-viewer/api'


class H(SimpleHTTPRequestHandler):
    def _proxy(self, method):
        n = int(self.headers.get('content-length') or 0)
        body = self.rfile.read(n) if n else None
        req = urllib.request.Request(api + self.path[len(PREFIX):], data=body, method=method, headers={'content-type': self.headers.get('content-type', 'application/json')})
        try:
            r = urllib.request.urlopen(req)
            code, data = r.status, r.read()
        except urllib.error.HTTPError as e:
            code, data = e.code, e.read()
        self.send_response(code)
        self.send_header('content-type', 'application/json')
        self.send_header('content-length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.startswith(PREFIX):
            return self._proxy('GET')
        return super().do_GET()

    def do_PUT(self):
        if self.path.startswith(PREFIX):
            return self._proxy('PUT')
        self.send_error(405)

    def log_message(self, fmt, *a):
        if len(a) > 1 and str(a[1]) != '200':
            print(fmt % a, flush=True)


ThreadingHTTPServer(('127.0.0.1', port), partial(H, directory=root)).serve_forever()
