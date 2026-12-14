"""Check the speech server's OpenAI-style API: every endpoint VoiceMode or the gate uses, every audio format.

Run: .venv\\Scripts\\python.exe test_api.py [base_url]     (default http://127.0.0.1:8000)
"""

import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid

import av

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
SAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test.mp3")
failures = []


def call(method, path, body=None, headers=None):
    req = urllib.request.Request(BASE + path, data=body, method=method, headers=headers or {})
    t = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read(), time.perf_counter() - t
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read(), time.perf_counter() - t


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        failures.append(name)


def speech(text, voice="af_heart", model="tts-1", fmt="mp3"):
    body = json.dumps({"model": model, "voice": voice, "input": text, "response_format": fmt}).encode()
    return call("POST", "/v1/audio/speech", body, {"Content-Type": "application/json"})


def transcribe(audio, filename, model="whisper-1", fmt="json", language=None):
    b = uuid.uuid4().hex
    fields = [("model", model), ("response_format", fmt)] + ([("language", language)] if language else [])
    parts = [f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields]
    parts.append(f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 f"Content-Type: application/octet-stream\r\n\r\n".encode() + audio + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    return call("POST", "/v1/audio/transcriptions", b"".join(parts),
                {"Content-Type": f"multipart/form-data; boundary={b}"})


def duration(data, fmt):
    if fmt == "pcm":
        return len(data) / 2 / 24000
    with av.open(io.BytesIO(data)) as c:
        frames = sum(f.samples for f in c.decode(audio=0))
        return frames / c.streams.audio[0].rate


st, ct, body, _ = call("GET", "/health")
check("GET /health", st == 200 and body == b"OK", f"{st} {body[:20]!r}")
st, ct, body, _ = call("GET", "/v1/models")
ids = [m["id"] for m in json.loads(body)["data"]] if st == 200 else []
check("GET /v1/models lists aliases", {"whisper-1", "tts-1", "tts-1-hd"} <= set(ids), ", ".join(ids))
st, ct, body, _ = call("GET", "/v1/audio/voices")
check("GET /v1/audio/voices", st == 200 and "af_heart" in json.loads(body)["voices"])

TEXT = "Hello from the desktop GPU."
for fmt in ("mp3", "wav", "opus", "aac", "flac", "pcm"):
    st, ct, body, dt = speech(TEXT, fmt=fmt)
    d = duration(body, fmt) if st == 200 else 0
    check(f"speech {fmt}", st == 200 and 1.0 < d < 4.0, f"{st}, {ct}, {len(body)} bytes, {d:.2f} s audio, {dt:.2f} s")

for model, voice in (("speaches-ai/Kokoro-82M-v1.0-ONNX", "af_heart"), ("tts-1-hd", "alloy"),
                     ("gpt-4o-mini-tts", "nova"), ("tts-1", "no-such-voice")):
    st, ct, body, dt = speech("Testing names.", voice=voice, model=model)
    check(f"speech model={model} voice={voice}", st == 200 and len(body) > 1000, f"{st}, {dt:.2f} s")

st, _, mp3, _ = speech(TEXT)
for fmt in ("json", "text", "verbose_json", "srt", "vtt"):
    st, ct, body, dt = transcribe(mp3, "speech.mp3", fmt=fmt)
    text = body.decode("utf-8", "replace")
    check(f"transcription {fmt}", st == 200 and "desktop" in text.lower(), f"{dt:.2f} s: {text[:70]!r}")

with open(SAMPLE, "rb") as f:
    sample = f.read()
for model in ("whisper-1", "deepdml/faster-whisper-large-v3-turbo-ct2"):
    st, ct, body, dt = transcribe(sample, "test.mp3", model=model, language="en")
    check(f"transcription test.mp3 model={model}", st == 200 and "desktop" in body.decode().lower(),
          f"{dt:.2f} s: {body.decode()[:60]}")

b = uuid.uuid4().hex
with open(SAMPLE, "rb") as f:
    part = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="test.mp3"\r\n\r\n'.encode() + f.read()
            + f"\r\n--{b}--\r\n".encode())
st, ct, body, dt = call("POST", "/v1/audio/language", part, {"Content-Type": f"multipart/form-data; boundary={b}"})
check("language of test.mp3 is English", st == 200 and json.loads(body)["english"] > 0.5, f"{dt:.2f} s: {body[:90]!r}")
st, ct, body, _ = transcribe(b"not audio at all", "x.mp3")
check("transcription of a bad file answers 4xx", 400 <= st < 500, f"{st}")
st, ct, body, _ = speech("Bad format.", fmt="ogg-vorbis")
check("speech with an unknown format answers 422", st == 422, f"{st}")

# Warm timings through HTTP, comparable with the Docker numbers in README.md
long_text = ("This is a longer test sentence for measuring Kokoro speech synthesis speed on the desktop server, "
             "so that the audio lasts around nine seconds.")
for label, text in (("short", TEXT), ("long", long_text)):
    times = [speech(text, fmt="wav")[3] for _ in range(3)]
    print(f"TIME speech {label} wav: " + ", ".join(f"{t:.2f}" for t in times) + " s")
times = [transcribe(sample, "test.mp3", language="en")[3] for _ in range(3)]
print("TIME transcription test.mp3: " + ", ".join(f"{t:.2f}" for t in times) + " s")

st, ct, body, _ = call("GET", "/idle")
check("GET /idle", st == 200 and json.loads(body)["seconds_since_audio"] < 5, body.decode())

print(f"\n{len(failures)} failed" + (": " + ", ".join(failures) if failures else ""))
sys.exit(1 if failures else 0)
