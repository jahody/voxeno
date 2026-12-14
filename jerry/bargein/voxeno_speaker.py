"""voxeno_speaker: is this the user's voice? A small speaker-recognition model on JERRY's CPU through onnxruntime.

The model (WeSpeaker ResNet34-LM, CC BY 4.0, 26.5 MB) turns speech into 256 numbers that depend on who is talking.
score() compares them with the user's stored profile: about 1 is the same voice, about 0 a stranger's.

  %LOCALAPPDATA%\\voxeno\\models\\voxceleb_resnet34_LM.onnx   huggingface.co/Wespeaker/wespeaker-voxceleb-resnet34-LM
  %LOCALAPPDATA%\\voxeno\\speaker.npy                         the user's profile (voxeno_enroll.py); never in git

Without onnxruntime, the model or the profile, available() is False and everyone is listened to.
The model wants Kaldi's log-mel features; they are computed here in numpy.
"""
import os

import numpy as np

import voxeno_turn as vt

SR16 = 16000
MODEL_FILE = os.path.join(vt.MODELS, "voxceleb_resnet34_LM.onnx")
PROFILE = os.environ.get("VOXENO_SPEAKER_PROFILE") or os.path.join(
    os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "voxeno", "speaker.npy")

N_FFT, WIN, HOP, N_MELS = 512, 400, 160, 80


def _mel_filters():
    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f, np.float64) / 700.0)

    pts = np.linspace(mel(20.0), mel(SR16 / 2), N_MELS + 2)
    m = mel(np.arange(N_FFT // 2) * SR16 / N_FFT)[None, :]
    left, mid, right = pts[:-2, None], pts[1:-1, None], pts[2:, None]
    return np.maximum(0.0, np.minimum((m - left) / (mid - left), (right - m) / (right - mid)))     # (80, 256)


_MEL = _mel_filters()
_WINDOW = np.hamming(WIN)


def features(x16):
    """16 kHz float audio in [-1, 1] -> (1, frames, 80): Kaldi fbank, each band's mean removed."""
    x = np.asarray(x16, np.float64) * 32768.0
    idx = np.arange(WIN)[None, :] + HOP * np.arange(1 + (len(x) - WIN) // HOP)[:, None]
    f = x[idx]
    f = f - f.mean(axis=1, keepdims=True)
    f = f - 0.97 * np.concatenate([f[:, :1], f[:, :-1]], axis=1)
    power = np.abs(np.fft.rfft(f * _WINDOW, n=N_FFT, axis=1)[:, :N_FFT // 2]) ** 2
    logmel = np.log(np.maximum(power @ _MEL.T, np.finfo(np.float32).eps))
    return (logmel - logmel.mean(axis=0))[None].astype(np.float32)


def voiced(x16):
    """The audio without its pauses (Silero VAD), so that silence doesn't blur the voice."""
    vad, keep = vt.SileroVad(), []
    for i in range(0, len(x16) - vad.WIN + 1, vad.WIN):
        win = x16[i:i + vad.WIN]
        if any(p >= 0.35 for p in vad.feed(win)):
            keep.append(win)
    return np.concatenate(keep) if keep else np.zeros(0, np.float32)


def embed(x16):
    """Speech -> a unit vector of 256 numbers."""
    s = vt._session(MODEL_FILE)
    e = np.asarray(s.run(None, {s.get_inputs()[0].name: features(x16)})[0]).reshape(-1)
    return e / np.linalg.norm(e)


class Speaker:
    MIN_S = 1.0                      # with less speech than this the model can't tell (speaker_eval.py)

    def __init__(self):
        self.profile = np.load(PROFILE)
        embed(np.random.default_rng(0).normal(0, 0.01, SR16).astype(np.float32))      # the first run is slow

    def score(self, x16, min_s=MIN_S):
        """(similarity to the user's voice, or None when there is too little speech to tell; seconds of speech).
        A long turn is judged by its start and its end and the better one counts, so that someone else talking in
        one part of it doesn't cost the user their words."""
        n = 4 * SR16
        parts = [x16] if len(x16) <= n else [x16[:n], x16[-n:]]
        best, longest = None, 0.0
        for v in map(voiced, parts):
            s = len(v) / SR16
            longest = max(longest, s)
            if s >= min_s:
                best = max(best if best is not None else -1.0, float(embed(v) @ self.profile))
        return best, longest


def available():
    try:
        return os.path.exists(MODEL_FILE) and os.path.exists(PROFILE) and vt.available("silero")
    except Exception:
        return False
