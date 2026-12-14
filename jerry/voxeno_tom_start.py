"""Claude Code PreToolUse hook on JERRY, matcher mcp__voicemode__converse (voxeno project).

Before each VoiceMode turn, ask TOM's gate (voxeno tom/speaches-gate.py, port 8001) to start the speech
server on port 8000. The gate answers {"ready": true, "cold": ..., "seconds": ...} once both models are
loaded: about 8-9 s from stopped, at once when already running.

Exit 0: server ready (or already answering on 8000). A cold start prints a short note for the user.
Exit 2: blocks the voice turn and tells Claude why (TOM's gate and server both unreachable, or not ready).

Fast path: if the gate said ready less than FRESH_S ago, the hook exits at once (~0.05 s instead of ~0.3 s on
every voice turn). The gate only stops the server after 15 min without a /start and without audio, so a server
that was ready 2 minutes ago is still running.
"""
import os
import sys
import time

HOST = os.environ.get("VOXENO_HOST", "tom")  # TOM's Tailscale MagicDNS name, the host VoiceMode uses (http://tom:8000/v1)
GATE, API = 8001, 8000
FRESH_S = 120
STAMP = os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "voxeno", "tom_ready.stamp")


def fresh():
    try:
        return time.time() - os.path.getmtime(STAMP) < FRESH_S
    except OSError:
        return False


def mark_ready():
    try:
        os.makedirs(os.path.dirname(STAMP), exist_ok=True)
        with open(STAMP, "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S"))
    except OSError:
        pass


def port_open(port, timeout=3.0):
    import socket
    try:
        with socket.create_connection((HOST, port), timeout=timeout):
            return True
    except OSError:
        return False


def main():
    if fresh():
        return 0
    import json                    # (imported here: the fast path above should start as little as possible)
    import urllib.request
    if port_open(GATE):
        try:
            with urllib.request.urlopen(f"http://{HOST}:{GATE}/start", timeout=120) as r:
                body = json.loads(r.read() or b"{}")
        except Exception as e:
            msg = f"TOM's speech gate (http://{HOST}:{GATE}/start) failed: {e}"
        else:
            if body.get("ready"):
                mark_ready()
                if body.get("cold"):
                    print(json.dumps({"systemMessage": f"Started the speech server on TOM ({body.get('seconds', '?')} s)."}))
                return 0
            msg = f"TOM's speech gate answered, but the server is not ready: {body}"
    elif port_open(API):
        return 0      # gate unreachable, but the server is already up: let the turn go ahead
    else:
        msg = (f"Voice mode can't run: TOM's speech gate ({HOST}:{GATE}) and speech server ({HOST}:{API}) don't answer. "
               "TOM is probably not signed in (the gate starts at Windows sign-in), or the gate stopped. "
               "Tell the user to sign in on TOM or start the gate there (voxeno README, 'Live gate').")
    print(msg, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
