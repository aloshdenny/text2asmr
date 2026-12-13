"""Hub API relay that adds the write token on the Mac, so a GPU box can upload to Hugging Face without ever holding it.

Runs on the Mac (127.0.0.1:18080); the box reaches it through `ssh -R` and sets HF_ENDPOINT=http://127.0.0.1:18080.
Only Hub API calls pass through here. File bytes go from the box straight to Hugging Face storage using the
short-lived, single-repo upload passes the Hub hands out (xet write tokens / presigned LFS URLs).
The token comes from the macOS Keychain (service hf-t2a-nvdet-write). Only repos under aoxo/ are reachable,
and repo deletion, renames, settings changes and token/user endpoints are refused."""
import http.client, re, subprocess, sys, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

TOKEN = subprocess.run(["security", "find-generic-password", "-s", "hf-t2a-nvdet-write", "-w"], capture_output=True, text=True, check=True).stdout.strip()
HOST = "huggingface.co"; NS = "aoxo"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length", "authorization"}
REPO_PATH = re.compile(rf"^/(api/)?((models|datasets|spaces)/)?{NS}/[^/?]+")
DENY = re.compile(r"^/api/(repos/(delete|move)|settings|whoami|.*/settings)")

def allowed(method, path):
    if DENY.match(path): return False
    if method in ("GET", "HEAD"): return True
    if path.startswith("/api/repos/create"): return True
    return bool(REPO_PATH.match(path)) and method in ("POST", "PUT")

class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, fmt, *a): sys.stderr.write("%s %s\n" % (time.strftime("%F %T"), fmt % a))
    def _go(self):
        n = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(n) if n else None
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            body = b""
            while True:
                size = int(self.rfile.readline().strip(), 16)
                if size == 0: self.rfile.readline(); break
                body += self.rfile.read(size); self.rfile.readline()
        if not allowed(self.command, self.path):
            msg = b'{"error":"refused by hf_auth_proxy"}'
            self.send_response(403); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(msg))); self.end_headers(); self.wfile.write(msg); return
        hdr = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        hdr["Authorization"] = f"Bearer {TOKEN}"; hdr["Host"] = HOST
        c = http.client.HTTPSConnection(HOST, timeout=300)
        c.request(self.command, self.path, body=body, headers=hdr); r = c.getresponse(); data = r.read()
        self.send_response(r.status, r.reason)
        for k, v in r.getheaders():
            if k.lower() not in HOP: self.send_header(k, v)
        self.send_header("Content-Length", str(len(data))); self.end_headers()
        if self.command != "HEAD": self.wfile.write(data)
        c.close()
    do_GET = do_HEAD = do_POST = do_PUT = do_DELETE = do_PATCH = _go

if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 18080), H).serve_forever()
