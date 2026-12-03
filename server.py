import http.server
import json
import os
import socketserver
from urllib.parse import urlparse

PORT = 8001
HOST = "0.0.0.0"  # Listen on localhost AND Tailscale interface
SHARE_KEY_ON_TAILSCALE = False  # Set True if you want your friend to use your .env key

def load_env(path=".env"):
    env = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    env[k.strip()] = v.strip().strip('"').strip("'")
    return env

class ReusableTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True

class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if any(part.startswith(".") for part in path.split("/")) or path.endswith("server.py"):
            self.send_error(404)
            return

        if urlparse(self.path).path == "/api/config":
            is_local = self.client_address[0] in ("127.0.0.1", "::1")
            key = ""
            if is_local or SHARE_KEY_ON_TAILSCALE:
                env = load_env()
                key = env.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"geminiKey": key}).encode())
            return
        super().do_GET()

if __name__ == "__main__":
    with ReusableTCPServer((HOST, PORT), Handler) as httpd:
        print(f"Local access:     http://localhost:{PORT}")
        ts_ip = load_env().get("TAILSCALE_IP")
        if ts_ip:
            print(f"Tailscale access: http://{ts_ip}:{PORT}")
        httpd.serve_forever()
