"""Sanity check of EchoCanceller on synthetic echo: mic = ref * room impulse response + noise."""
import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
import voxeno_aec as va
rng = np.random.default_rng(0)
z = np.load(pathlib.Path(__file__).parent / "results" / "aec_claude_only_a.npz")
from scipy.signal import resample_poly, lfilter
ref = resample_poly(z["ref"], 2, 3)
h = np.zeros(1200); h[40] = 0.6; h[41:1200] = 0.3 * rng.standard_normal(1159) * np.exp(-np.arange(1159) / 200)
mic = lfilter(h, 1, ref) + 20 * rng.standard_normal(len(ref))
for mu, eps in [(0.4, 1e-3), (0.2, 1e-2), (0.1, 0.1), (0.5, 0.1)]:
    a = va.EchoCanceller(mu=mu, eps=eps); N = a.N; res = np.zeros_like(mic)
    for i in range(0, len(mic) - N + 1, N):
        res[i:i + N], _ = a.process(mic[i:i + N], ref[i:i + N])
    s = slice(len(mic) // 2, len(mic) - N)
    print(f"mu {mu} eps {eps}: ERLE second half {10 * np.log10(np.sum(mic[s] ** 2) / np.sum(res[s] ** 2)):5.1f} dB")
