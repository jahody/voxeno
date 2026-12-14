"""Standalone test inside the speaches container: compare Kokoro on CUDA vs CPU execution providers.

Does not touch the running server; it builds its own onnxruntime sessions from the cached model files.
"""

import time

import onnxruntime as ort
from kokoro_onnx import Kokoro

from speaches.executors.kokoro.utils import model_registry

TEXT = (
    "This is a longer test sentence for measuring Kokoro speech synthesis speed on the desktop server, "
    "so that the audio lasts around nine seconds."
)

files = model_registry.get_model_files("speaches-ai/Kokoro-82M-v1.0-ONNX")
print("model file:", files.model)

for label, providers in [
    ("CUDA first", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    ("CPU first (what the server got)", ["CPUExecutionProvider", "CUDAExecutionProvider"]),
]:
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(files.model), providers=providers)
    kokoro = Kokoro.from_session(sess, str(files.voices))
    load_s = time.perf_counter() - t0
    print(f"\n== {label}: requested {providers}")
    print(f"   session.get_providers() = {sess.get_providers()}   (load {load_s:.2f}s)")
    for i in range(3):
        t = time.perf_counter()
        samples, sr = kokoro.create(TEXT, voice="af_heart", speed=1.0, lang="en-us")
        dt = time.perf_counter() - t
        audio_s = len(samples) / sr
        print(f"   run {i + 1}: {dt:.2f}s for {audio_s:.2f}s audio -> {audio_s / dt:.1f}x real time")
    del kokoro, sess
