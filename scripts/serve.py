"""Static server for the three.js web viewer.

Usage: python scripts/serve.py [--port 8765] [--no-open]
Serves web/ at http://127.0.0.1:<port>/ (model.glb, landmarks.json, vendor/, index.html).
"""
import argparse
import functools
import http.server
import os
import webbrowser


class Handler(http.server.SimpleHTTPRequestHandler):
    """Adds a few MIME types SimpleHTTPRequestHandler may not know on Windows."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        '.glb': 'model/gltf-binary',
        '.gltf': 'model/gltf+json',
        '.js': 'text/javascript',
        '.mjs': 'text/javascript',
        '.json': 'application/json',
        '.html': 'text/html; charset=utf-8',
    }

    def end_headers(self):
        # Never cache during local development so edits show up on refresh.
        self.send_header('Cache-Control', 'no-store')
        super().end_headers()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8765)
    ap.add_argument('--no-open', action='store_true')
    a = ap.parse_args()
    web = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'web')
    h = functools.partial(Handler, directory=web)
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', a.port), h)
    url = f'http://127.0.0.1:{a.port}/'
    print('Serving', web, 'at', url, flush=True)
    if not a.no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == '__main__':
    main()
