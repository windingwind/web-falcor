"""A478 scene viewer comment endpoint: GET / PUT of ONE file (comments.json), nothing else.

  python3 server.py [--port 8768] [--file /Users/.../scene-viewer/comments.json] [--scenes .../data/scenes.json]
Binds 127.0.0.1 only (tailscale serve maps https://...:10000/v2r/scene-viewer/api -> here).
GET  .../comments           -> the whole JSON object {scene_id: {comment, reviewed, updated}}
PUT  .../comments  {id, comment, reviewed} -> merges that one entry (id must be a listed scene), atomic write, returns it
"""
import argparse
import json
import os
import tempfile
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ap = argparse.ArgumentParser()
ap.add_argument('--port', type=int, default=8768)
ap.add_argument('--file', default='/Users/wangxiangyu/Research/reports/v2r/scene-viewer/comments.json')
ap.add_argument('--scenes', default='/Users/wangxiangyu/Research/reports/v2r/scene-viewer/data/scenes.json')
args = ap.parse_args()
LOCK = threading.Lock()
MAX_BODY = 256 * 1024


def scene_ids():
    try:
        return {s['id'] for s in json.load(open(args.scenes))['scenes']}
    except Exception:
        return set()


def read_all():
    try:
        with open(args.file) as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except FileNotFoundError:
        return {}


def write_all(d):
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(args.file), prefix='.comments-', suffix='.tmp')
    with os.fdopen(fd, 'w') as f:
        json.dump(d, f, ensure_ascii=False, indent=1, sort_keys=True)
        f.write('\n')
    os.replace(tmp, args.file)


class H(BaseHTTPRequestHandler):
    server_version = 'a478-comments/1'

    def _ok_path(self):
        p = self.path.split('?', 1)[0].rstrip('/')
        return p.endswith('/comments') or p == 'comments' or p.endswith('/comments.json')

    def _send(self, code, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('content-type', 'application/json; charset=utf-8')
        self.send_header('cache-control', 'no-store')
        self.send_header('content-length', str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if not self._ok_path():
            return self._send(404, {'error': 'not found'})
        with LOCK:
            return self._send(200, read_all())

    def do_PUT(self):
        if not self._ok_path():
            return self._send(404, {'error': 'not found'})
        n = int(self.headers.get('content-length') or 0)
        if n <= 0 or n > MAX_BODY:
            return self._send(413, {'error': 'body size'})
        try:
            q = json.loads(self.rfile.read(n))
            sid, comment, reviewed = q['id'], q.get('comment', ''), q.get('reviewed', False)
            if not isinstance(sid, str) or not isinstance(comment, str) or not isinstance(reviewed, bool):
                raise ValueError('types')
        except Exception as e:
            return self._send(400, {'error': f'bad request: {e}'})
        if sid not in scene_ids():
            return self._send(400, {'error': 'unknown scene id'})
        entry = {'comment': comment, 'reviewed': reviewed, 'updated': datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')}
        with LOCK:
            d = read_all()
            d[sid] = entry
            write_all(d)
        return self._send(200, {'ok': True, 'id': sid, 'entry': entry})

    def do_POST(self):
        self._send(405, {'error': 'GET or PUT only'})

    do_DELETE = do_PATCH = do_POST

    def log_message(self, fmt, *a):
        print('%s %s' % (datetime.now().strftime('%F %T'), fmt % a), flush=True)


ThreadingHTTPServer(('127.0.0.1', args.port), H).serve_forever()
