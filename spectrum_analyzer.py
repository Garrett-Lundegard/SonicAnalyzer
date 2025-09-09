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

def plot_spectrum(y, sr, nfft=4096, peak_db=-40.0, basename="figure", save_dir=None, show=True):
    if len(y) < nfft:
        y = np.pad(y, (0, nfft - len(y)))
    frame = y[:nfft]
    window = get_window("hann", nfft)
    spec = np.fft.rfft(frame * window, n=nfft)
    mag = np.abs(spec) / (np.sum(window)/2.0)
    freq = np.fft.rfftfreq(nfft, 1.0/sr)
    mag_db = db(mag)
    thr = np.max(mag_db) + peak_db
    peaks = np.where(mag_db >= thr)[0]
    plt.figure()
    plt.semilogx(freq + 1e-9, mag_db)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Magnitude (dB)")
    plt.title("Magnitude Spectrum")
    plt.grid(True, which="both", linestyle=":")
    if peaks.size > 0:
        plt.scatter(freq[peaks], mag_db[peaks], marker="x")
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        plt.savefig(os.path.join(save_dir, f"spectrum_{basename}.png"), dpi=150)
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
