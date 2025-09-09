#!/usr/bin/env python3
"""
Simple WAV Spectrum & Spectrogram Analyzer

Usage:
  python spectrum_analyzer.py input.wav [--sr TARGET_SR] [--start 0.0] [--end 0.0]
                                       [--nfft 4096] [--hop 1024] [--peak_db -40]
                                       [--save_dir ./out] [--no_show]

Examples:
  python spectrum_analyzer.py song.wav
  python spectrum_analyzer.py loop.wav --start 5.0 --end 15.0 --nfft 8192 --hop 2048 --no_show --save_dir ./figs
"""
import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
from scipy.signal import get_window

def db(x, floor=-120.0):
    x = np.maximum(x, 1e-20)
    return np.maximum(20.0 * np.log10(x), floor)

def read_wav_mono(path, target_sr=None):
    sr, data = wavfile.read(path)
    if data.dtype == np.int16:
        y = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        y = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        y = (data.astype(np.float32) - 128.0) / 128.0
    else:
        y = data.astype(np.float32)
    if y.ndim == 2:
        y = np.mean(y, axis=1)
    if target_sr and target_sr != sr:
        t_old = np.linspace(0, len(y)/sr, num=len(y), endpoint=False)
        new_len = int(round(len(y) * target_sr / sr))
        t_new = np.linspace(0, len(y)/sr, num=new_len, endpoint=False)
        y = np.interp(t_new, t_old, y).astype(np.float32)
        sr = target_sr
    return sr, y

def trim_audio(y, sr, start_s=0.0, end_s=0.0):
    n = len(y)
    start = int(max(0, start_s * sr))
    end = int(n if end_s <= 0.0 else min(n, end_s * sr))
    if end <= start:
        return np.array([], dtype=y.dtype)
    return y[start:end]

def plot_spectrum(y, sr, nfft=4096, peak_db=-40.0, basename="figure",
                  save_dir=None, show=True, fmin=20.0, fmax=20000.0, geq_marks=True):
    """
    Plot a single-frame magnitude spectrum with a log-frequency axis,
    cropped to [fmin, min(fmax, sr/2)] and optional graphic-EQ style ticks.
    """
    import matplotlib.ticker as mticker

    # Frame prep
    if len(y) < nfft:
        y = np.pad(y, (0, nfft - len(y)))
    frame = y[:nfft]
    window = get_window("hann", nfft, fftbins=True)
    spec = np.fft.rfft(frame * window, n=nfft)
    mag = np.abs(spec) / (np.sum(window) / 2.0)
    freq = np.fft.rfftfreq(nfft, 1.0 / sr)
    mag_db = db(mag)

    # Plot (log-x)
    plt.figure()
    # add tiny epsilon to avoid log(0) if any zeros slip in
    plt.semilogx(freq + 1e-12, mag_db)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.title(f"Magnitude Spectrum (Hann, NFFT={nfft})")
    plt.grid(True, which="both", linestyle=":")

    # Crop to sensible range
    lo = max(fmin, 1.0)  # guard against <1 Hz on log axis
    hi = min(fmax, sr * 0.5)
    if hi <= lo:
        hi = sr * 0.5
    plt.xlim(lo, hi)

    # GEQ-style ticks and optional guide lines
    if geq_marks:
        geq_centers = np.array([31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000])
        centers_in_range = geq_centers[(geq_centers >= lo) & (geq_centers <= hi)]
        if centers_in_range.size:
            # Ticks & labels (use “1k”, “2k”, etc.)
            def lab(f):
                return f"{int(f/1000)}k" if f >= 1000 else f"{f:g}"
            plt.xticks(centers_in_range, [lab(f) for f in centers_in_range])
            # Light vertical guides
            for f in centers_in_range:
                plt.axvline(f, linestyle=":", linewidth=0.6)

    # Peak markers (unchanged)
    thr = np.max(mag_db) + peak_db
    peaks = np.where(mag_db >= thr)[0]
    if peaks.size > 0:
        p_freq = freq[peaks]
        p_val = mag_db[peaks]
        # show only peaks inside our visible range
        mask = (p_freq >= lo) & (p_freq <= hi)
        if np.any(mask):
            plt.scatter(p_freq[mask], p_val[mask], marker="x")
            top_idx = np.argsort(p_val[mask])[-8:][::-1]
            pf = p_freq[mask][top_idx]
            pv = p_val[mask][top_idx]
            for f, v in zip(pf, pv):
                plt.annotate(f"{f:.1f} Hz", (f, v), textcoords="offset points", xytext=(4, 4), fontsize=8)

    # Save/show
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        out_path = os.path.join(save_dir, f"spectrum_{basename}.png")
        plt.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close()


def plot_spectrogram(y, sr, nfft=4096, hop=1024, basename="figure", save_dir=None, show=True):
    window = get_window("hann", nfft).astype(np.float32)
    nframes = 1 + max(0, (len(y) - nfft) // hop)
    spec = np.empty((nfft//2 + 1, nframes), dtype=np.float32)
    for i in range(nframes):
        start = i * hop
        frame = y[start:start+nfft]
        if len(frame) < nfft:
            frame = np.pad(frame, (0, nfft - len(frame)))
        spec[:, i] = np.abs(np.fft.rfft(frame * window))
    spec_db = db(spec)
    times = np.arange(nframes) * (hop / sr)
    freqs = np.fft.rfftfreq(nfft, 1.0/sr)
    plt.figure()
    plt.imshow(spec_db, aspect="auto", origin="lower",
               extent=[times[0], times[-1] if len(times)>1 else hop/sr,
                       freqs[0], freqs[-1]])
    plt.xlabel("Time (s)")
    plt.ylabel("Frequency (Hz)")
    plt.title("Spectrogram")
    plt.colorbar(label="dB")
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f"spectrogram_{basename}.png"), dpi=150)
    if show:
        plt.show()
    else:
        plt.close()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", help="Path to a .wav file")
    ap.add_argument("--sr", type=int, default=0)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float, default=0.0)
    ap.add_argument("--nfft", type=int, default=4096)
    ap.add_argument("--hop", type=int, default=1024)
    ap.add_argument("--peak_db", type=float, default=-40.0)
    ap.add_argument("--save_dir", type=str, default="")
    ap.add_argument("--no_show", action="store_true")
    args = ap.parse_args()

    sr_target = None if args.sr <= 0 else args.sr
    sr, y = read_wav_mono(args.wav, target_sr=sr_target)
    y = trim_audio(y, sr, args.start, args.end)
    if y.size == 0:
        print("Trimmed audio is empty.")
        sys.exit(1)
    base = os.path.splitext(os.path.basename(args.wav))[0]
    save_dir = args.save_dir if args.save_dir else None
    show = not args.no_show
    plot_spectrum(y, sr, args.nfft, args.peak_db, base, save_dir, show)
    plot_spectrogram(y, sr, args.nfft, args.hop, base, save_dir, show)

if __name__ == "__main__":
    main()
