"""Native (no Docker) test of the voxeno speech stack on TOM.

Loads the same two models Speaches uses (Whisper large-v3-turbo via faster-whisper, Kokoro-82M via
kokoro-onnx) straight on the GPU, then measures load time, warm request time, process RAM and GPU memory.
Run: .venv\\Scripts\\python.exe bench.py <label>
"""

import glob
import json
import os
import subprocess
import sys
import time
import wave

T0 = time.perf_counter()
HERE = os.path.dirname(os.path.abspath(__file__))
LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"

# Make the CUDA 12 DLLs from the nvidia-*-cu12 wheels findable for ctranslate2 and onnxruntime.
SITE = os.path.join(sys.prefix, "Lib", "site-packages")
BINS = sorted({os.path.dirname(p) for p in glob.glob(os.path.join(SITE, "nvidia", "**", "*.dll"), recursive=True)})
os.environ["PATH"] = os.pathsep.join(BINS + [os.environ["PATH"]])
for b in BINS:
    os.add_dll_directory(b)

import numpy as np  # noqa: E402
import psutil  # noqa: E402

STT_MODEL = "deepdml/faster-whisper-large-v3-turbo-ct2"
TTS_REPO = "speaches-ai/Kokoro-82M-v1.0-ONNX"
SHORT = "Hello from the desktop GPU."
LONG = ("This is a longer test sentence for measuring Kokoro speech synthesis speed on the desktop server, "
        "so that the audio lasts around nine seconds.")
SAMPLE_MP3 = os.path.join(os.path.dirname(HERE), "test.mp3")
PROC = psutil.Process()


def gpu_used_mib():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])


def ram_mib():
    m = PROC.memory_info()
    return {"working_set": round(m.rss / 2**20), "private": round(getattr(m, "private", 0) / 2**20)}


def since(t):
    return round(time.perf_counter() - t, 2)


def write_wav(path, samples, sr):
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


res = {"label": LABEL, "gpu_before_mib": gpu_used_mib(), "ram_before_mib": ram_mib()}

# --- imports and model loading ------------------------------------------------------------
t = time.perf_counter()
import onnxruntime as ort  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
from kokoro_onnx import Kokoro  # noqa: E402
res["import_s"] = since(t)

t = time.perf_counter()
whisper = WhisperModel(STT_MODEL, device="cuda", compute_type="float16")
res["stt_load_s"] = since(t)

t = time.perf_counter()
model_path = hf_hub_download(TTS_REPO, "model.onnx")
voices_path = hf_hub_download(TTS_REPO, "voices.bin")
if hasattr(ort, "preload_dlls"):
    ort.preload_dlls()
sess = ort.InferenceSession(model_path, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
kokoro = Kokoro.from_session(sess, voices_path)
res["tts_load_s"] = since(t)
res["tts_providers"] = sess.get_providers()


def tts(text):
    t = time.perf_counter()
    samples, sr = kokoro.create(text, voice="af_heart", speed=1.0, lang="en-us")
    return time.perf_counter() - t, samples, sr


def stt(path):
    t = time.perf_counter()
    segments, _ = whisper.transcribe(path, language="en")
    text = "".join(s.text for s in segments).strip()
    return time.perf_counter() - t, text


# --- warm-up, like the gate: one TTS request, then transcribe its audio --------------------
t = time.perf_counter()
_, samples, sr = tts("Voice server ready.")
warm_wav = os.path.join(HERE, "warm.wav")
write_wav(warm_wav, samples, sr)
_, heard = stt(warm_wav)
res["warmup_s"] = since(t)
res["warmup_heard"] = heard
res["ready_after_s"] = since(T0)
res["gpu_ready_mib"] = gpu_used_mib()
res["ram_ready_mib"] = ram_mib()

# --- warm timings ----------------------------------------------------------------------------
for name, text in (("tts_short", SHORT), ("tts_long", LONG)):
    runs = [tts(text) for _ in range(5)]
    res[name + "_s"] = [round(r[0], 3) for r in runs]
    res[name + "_audio_s"] = round(len(runs[-1][1]) / runs[-1][2], 2)
    if name == "tts_long":
        long_wav = os.path.join(HERE, "long.wav")
        write_wav(long_wav, runs[-1][1], runs[-1][2])

for name, path in (("stt_sample_mp3", SAMPLE_MP3), ("stt_long", long_wav)):
    runs = [stt(path) for _ in range(5)]
    res[name + "_s"] = [round(r[0], 3) for r in runs]
    res[name + "_text"] = runs[-1][1]

res["gpu_after_mib"] = gpu_used_mib()
res["ram_after_mib"] = ram_mib()
res["ram_peak_working_set_mib"] = round(PROC.memory_info().peak_wset / 2**20) if hasattr(PROC.memory_info(), "peak_wset") else None
res["gpu_used_by_stack_mib"] = res["gpu_after_mib"] - res["gpu_before_mib"]
res["total_s"] = since(T0)

out = json.dumps(res, indent=2)
print(out)
with open(os.path.join(HERE, f"bench-{LABEL}.json"), "w", encoding="utf-8") as f:
    f.write(out)

# Exit timing: measured by the caller around the whole process.
