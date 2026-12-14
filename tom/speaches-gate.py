"""Speech server on-demand gate for TOM.

Listens on TOM's Tailscale address, port 8001 (nothing else can reach it). The address comes from --bind,
the VOXENO_BIND environment variable or "tailscale_ip" in voxeno.local.json at the repo root, in that order:
  GET /start   start the native speech server (voxeno/native/server.py), warm both models and answer
               once ready; answers at once when the server is already up
  GET /stop    stop the speech server now
  GET /status  JSON state
After --idle-min minutes with no /start call and no speech/transcription request (the server's /idle),
it stops the speech server, giving the GPU memory and RAM back.

The server is a plain Windows process; Docker is no longer involved. The Docker version of this gate is
is kept in the history bundle, not in the repo.

Started hidden at sign-in from HKCU\\...\\Run "Speaches gate" with pythonw.exe.
Log: speaches-gate.log next to this file. The server's own log is native/server.log.
"""

import argparse
import errno
import json
import logging
import logging.handlers
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
NATIVE = HERE.parent / "native"
SERVER_PYTHON = NATIVE / ".venv" / "Scripts" / "python.exe"
SERVER_SCRIPT = NATIVE / "server.py"
SERVER_PORT = 8000
SPEACHES = f"http://127.0.0.1:{SERVER_PORT}"
TTS_MODEL = "speaches-ai/Kokoro-82M-v1.0-ONNX"
STT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
LOCAL_CONFIG = HERE.parent / "voxeno.local.json"  # per-machine settings, not in git


def local_setting(key, default=None):
    """A value from voxeno.local.json (gitignored), or default when the file or key is missing."""
    try:
        return json.loads(LOCAL_CONFIG.read_text(encoding="utf-8")).get(key, default)
    except (OSError, ValueError):
        return default


log = logging.getLogger("speaches-gate")
lock = threading.Lock()  # serialises starting and stopping
state = {"busy": None, "last_activity": time.time(), "last_cold_start_s": None, "idle_min": 15.0,
         "bind": None, "proc": None}


def run(cmd, timeout):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout, creationflags=NO_WINDOW)
        return p.returncode, ((p.stdout or "") + (p.stderr or "")).strip()
    except subprocess.TimeoutExpired:
        return -1, f"timed out after {timeout}s"
    except OSError as e:
        return -1, str(e)


def http(path, method="GET", timeout=3):
    req = urllib.request.Request(SPEACHES + path, method=method, data=b"" if method == "POST" else None)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read()


def port_open():
    """Quick check: on Windows a refused connection to a closed local port takes about 2 s, so time out early."""
    try:
        with socket.create_connection(("127.0.0.1", SERVER_PORT), timeout=0.3):
            return True
    except OSError:
        return False


def healthy():
    if not port_open():
        return False
    try:
        return http("/health")[0] == 200
    except (urllib.error.URLError, OSError):
        return False


def server_pid():
    """PID of the process listening on 127.0.0.1:8000, if it is a Python process."""
    rc, out = run(["netstat", "-ano", "-p", "TCP"], 20)
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 5 and parts[1] == f"127.0.0.1:{SERVER_PORT}" and parts[3] == "LISTENING":
            pid = int(parts[4])
            rc, img = run(["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"], 15)
            return pid if "python" in img.lower() else None
    return None


def wait_for(check, seconds, step=1.0):
    end = time.time() + seconds
    while time.time() < end:
        if check():
            return True
        time.sleep(step)
    return check()


def start_server():
    console = open(NATIVE / "server-console.log", "w", encoding="utf-8")
    proc = subprocess.Popen([str(SERVER_PYTHON), str(SERVER_SCRIPT), "--hosts", f"127.0.0.1,{state['bind']}",
                             "--port", str(SERVER_PORT)],
                            cwd=str(NATIVE), stdin=subprocess.DEVNULL, stdout=console, stderr=subprocess.STDOUT,
                            creationflags=NO_WINDOW)
    console.close()
    state["proc"] = proc
    log.info("started speech server (launcher pid %d)", proc.pid)
    return proc


def warm_up():
    """One tiny TTS request, then transcribe its audio, so both models have run once on the GPU."""
    body = json.dumps({"model": TTS_MODEL, "voice": "af_heart", "input": "Voice server ready.",
                       "response_format": "wav"}).encode()
    req = urllib.request.Request(SPEACHES + "/v1/audio/speech", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as r:
        wav = r.read()
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in (("model", STT_MODEL), ("language", "en"))]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="warm.wav"\r\n'
                 f"Content-Type: audio/wav\r\n\r\n".encode() + wav + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    req = urllib.request.Request(SPEACHES + "/v1/audio/transcriptions", data=b"".join(parts),
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.loads(r.read()).get("text", "")


def ensure_up():
    state["last_activity"] = time.time()
    if state["busy"] is None and healthy():
        return {"ready": True, "cold": False, "seconds": 0}
    with lock:
        if healthy():  # another request brought it up while this one waited
            state["last_activity"] = time.time()
            return {"ready": True, "cold": False, "seconds": 0}
        t0 = time.time()
        state["busy"] = "starting"
        try:
            proc = None if server_pid() else start_server()
            exited = lambda: proc is not None and proc.poll() is not None  # noqa: E731
            wait_for(lambda: healthy() or exited(), 120, 0.5)
            if not healthy():
                why = f"exited with code {proc.returncode}" if exited() else "not healthy within 120 s"
                raise RuntimeError(f"speech server {why}; see native\\server-console.log")
            heard = warm_up()
            secs = round(time.time() - t0, 1)
            state["last_cold_start_s"] = secs
            log.info("ready in %.1f s (warm-up transcript: %r)", secs, heard)
            return {"ready": True, "cold": True, "seconds": secs}
        finally:
            state["busy"] = None
            state["last_activity"] = time.time()


def shutdown(reason):
    with lock:
        state["busy"] = "stopping"
        try:
            log.info("shutting down: %s", reason)
            if server_pid() is None:
                log.info("speech server is not running")
                return
            try:
                http("/shutdown", method="POST", timeout=5)
            except (urllib.error.URLError, OSError) as e:
                log.warning("shutdown request failed: %s", e)
            if not wait_for(lambda: server_pid() is None, 20, 0.5):
                pid = server_pid()
                if pid:
                    rc, out = run(["taskkill", "/PID", str(pid), "/T", "/F"], 30)
                    log.info("killed speech server pid %d: rc=%s %s", pid, rc, out[-200:])
            log.info("shut down")
        finally:
            state["busy"] = None


def idle_seconds():
    try:
        return json.loads(http("/idle")[1])["seconds_since_audio"]
    except (urllib.error.URLError, OSError, ValueError, KeyError):
        return None


def idle_watcher():
    while True:
        time.sleep(60)
        try:
            idle_s = state["idle_min"] * 60
            if state["busy"] or time.time() - state["last_activity"] < idle_s:
                continue
            if not healthy():
                continue
            secs = idle_seconds()
            if secs is not None and secs < idle_s:
                continue  # the server was used directly (without /start) inside the idle window
            shutdown(f"idle for {state['idle_min']:g} min")
        except Exception:
            log.exception("idle watcher error")


def status():
    return {"server": healthy(), "busy": state["busy"],
            "idle_minutes": round((time.time() - state["last_activity"]) / 60, 1),
            "idle_stop_after_minutes": state["idle_min"],
            "last_cold_start_seconds": state["last_cold_start_s"]}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/")
        try:
            if path == "/start":
                self._send(200, ensure_up())
            elif path == "/stop":
                threading.Thread(target=shutdown, args=("asked via /stop",), daemon=True).start()
                self._send(202, {"stopping": True})
            elif path in ("", "/status"):
                self._send(200, status())
            else:
                self._send(404, {"error": "use /start, /stop or /status"})
        except Exception as e:
            log.exception("request %s failed", path)
            try:
                self._send(500, {"ready": False, "error": str(e)})
            except OSError:
                pass

    do_POST = do_GET

    def log_message(self, fmt, *args):
        log.info("%s %s", self.client_address[0], fmt % args)


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows SO_REUSEADDR would let a second copy bind the same port
    daemon_threads = True

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def handle_error(self, request, client_address):
        log.exception("error handling request from %s", client_address)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bind", default=os.environ.get("VOXENO_BIND") or local_setting("tailscale_ip"),
                    help="TOM's Tailscale IPv4 address (default: VOXENO_BIND or tailscale_ip in voxeno.local.json)")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--idle-min", type=float, default=15.0)
    ap.add_argument("--log", default=str(HERE / "speaches-gate.log"))
    args = ap.parse_args()
    state["idle_min"] = args.idle_min
    state["bind"] = args.bind

    for name in ("stdout", "stderr"):  # pythonw has no console
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w"))
    handler = logging.handlers.RotatingFileHandler(args.log, maxBytes=1_000_000, backupCount=2, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[handler],
                        format="%(asctime)s %(levelname)s %(message)s")
    if not args.bind:
        log.error("no address to listen on: pass --bind, set VOXENO_BIND or put tailscale_ip in %s", LOCAL_CONFIG)
        return

    while True:
        try:
            server = Server((args.bind, args.port), Handler)
            break
        except OSError as e:
            if getattr(e, "winerror", None) == 10048 or e.errno == errno.EADDRINUSE:
                log.error("port %d is already in use (another copy running?); exiting", args.port)
                return
            log.warning("cannot listen on %s:%d yet (%s); retrying in 15 s", args.bind, args.port, e)
            time.sleep(15)

    threading.Thread(target=idle_watcher, daemon=True).start()
    log.info("listening on http://%s:%d, native speech server, idle stop after %g min",
             args.bind, args.port, args.idle_min)
    server.serve_forever()


if __name__ == "__main__":
    main()
