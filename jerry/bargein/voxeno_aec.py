"""Echo canceller + barge-in detector for VoiceMode on JERRY (laptop speakers + built-in mic).

EchoCanceller: partitioned-block frequency-domain NLMS (PBFDAF, overlap-save) at 16 kHz.
BargeInDetector: decides "the user is talking over the playback" from the echo-cancelled residual.
Both work block by block, so the same code runs offline (tests) and live (inside VoiceMode)."""
import numpy as np

FS = 16000


class EchoCanceller:
    def __init__(self, block=256, partitions=10, mu=0.4, eps=1e-3):
        self.N, self.P, self.mu, self.eps = block, partitions, mu, eps
        self.W = np.zeros((partitions, block + 1), complex)       # filter, one spectrum per partition
        self.Xh = np.zeros((partitions, block + 1), complex)      # history of reference spectra
        self.xprev = np.zeros(block)
        self.pow = np.full(block + 1, 1.0)                         # smoothed reference power per bin
        self.win = np.concatenate([np.zeros(block), np.ones(block)])

    def process(self, mic, ref, adapt=True):
        """mic, ref: float arrays of length block (aligned). Returns (residual, echo_estimate)."""
        N = self.N
        X = np.fft.rfft(np.concatenate([self.xprev, ref])); self.xprev = ref.copy()
        self.Xh = np.roll(self.Xh, 1, axis=0); self.Xh[0] = X
        Y = np.sum(self.W * self.Xh, axis=0)
        y = np.fft.irfft(Y)[N:]
        e = mic - y
        # Normalise by the reference power held in the whole filter (sum over partitions, smoothed), as Speex's MDF does.
        self.pow = 0.7 * self.pow + 0.3 * np.sum(np.abs(self.Xh) ** 2, axis=0)
        # Learn only while the reference carries sound: during its silences there is nothing to learn, and the mic
        # noise would push the filter away (the regularisation floor is absolute, in int16 units, for the same reason).
        if adapt and np.sqrt(np.mean(ref ** 2)) > 60:
            E = np.fft.rfft(np.concatenate([np.zeros(N), e]))
            G = self.mu * E / (self.pow + self.eps * np.mean(self.pow) + 2 * N * 40.0 ** 2)
            for p in range(self.P):
                g = np.fft.irfft(np.conj(self.Xh[p]) * G)[:N]      # gradient constraint (overlap-save)
                self.W[p] += np.fft.rfft(np.concatenate([g, np.zeros(N)]))
        return e, y


def estimate_delay(mic, ref, fs=FS, max_delay=1.5):
    """Delay (samples) of ref inside mic by GCC-PHAT."""
    n = 1 << int(np.ceil(np.log2(len(mic) + len(ref))))
    R = np.fft.rfft(mic, n) * np.conj(np.fft.rfft(ref, n))
    cc = np.fft.irfft(R / (np.abs(R) + 1e-9), n)
    m = int(max_delay * fs)
    return int(np.argmax(cc[:m]))


class BargeInDetector:
    """Frame decision on the residual: speech-like (webrtcvad), clearly above the noise floor, and clearly above what
    is left of the echo. Triggers when `need` of the last `window` 30 ms frames qualify."""
    def __init__(self, vad_level=2, k_echo=0.5, k_noise=4.0, need=6, window=8):
        import webrtcvad
        self.vad = webrtcvad.Vad(vad_level)
        self.k_echo, self.k_noise, self.need, self.window = k_echo, k_noise, need, window
        self.noise = None
        self.hist = []

    def frame(self, resid, echo_est):
        """resid, echo_est: 480 samples (30 ms at 16 kHz). Returns (triggered, speech_frame)."""
        er = float(np.sqrt(np.mean(resid ** 2)) + 1e-6)
        yr = float(np.sqrt(np.mean(echo_est ** 2)) + 1e-6)
        if self.noise is None:
            self.noise = er
        if yr < 30:                                               # no echo now: track the noise floor
            self.noise = 0.98 * self.noise + 0.02 * er if er < 3 * self.noise else self.noise * 1.002
        v = self.vad.is_speech(np.clip(resid, -32768, 32767).astype(np.int16).tobytes(), FS)
        speech = v and er > self.k_noise * self.noise and er > self.k_echo * yr
        self.hist = (self.hist + [speech])[-self.window:]
        return sum(self.hist) >= self.need, speech
