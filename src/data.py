"""Memuat ESC-50, resample ke 32 kHz, dan menyimpan cache numpy agar training di CPU cepat."""
import os
import numpy as np
import pandas as pd
import torch
import torchaudio.functional as AF
import soundfile as sf

SR = 32000
CLIP_LEN = 5 * SR  # semua klip ESC-50 berdurasi 5 detik


def load_meta(esc_dir):
    return pd.read_csv(os.path.join(esc_dir, "meta", "esc50.csv"))


def build_cache(esc_dir, cache_path):
    """Membaca 2.000 wav (44,1 kHz), resample ke 32 kHz, simpan float16 [2000, 160000]."""
    meta = load_meta(esc_dir)
    out = np.zeros((len(meta), CLIP_LEN), dtype=np.float16)
    for i, fn in enumerate(meta.filename):
        wav, sr = sf.read(os.path.join(esc_dir, "audio", fn), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        wav = AF.resample(torch.from_numpy(wav), sr, SR).numpy()
        wav = wav[:CLIP_LEN]
        out[i, : len(wav)] = wav
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    np.save(cache_path, out)
    return out


def load_cache(esc_dir, cache_path):
    if os.path.exists(cache_path):
        return np.load(cache_path)
    print("Membuat cache audio 32 kHz (sekali saja)...")
    return build_cache(esc_dir, cache_path)


class WaveDataset(torch.utils.data.Dataset):
    """Dataset waveform dengan augmentasi ringan ala EfficientAT: roll waktu dan gain acak."""

    def __init__(self, waves, labels, train=False, gain_db=12, roll=True):
        self.waves, self.labels = waves, labels
        self.train, self.gain_db, self.roll = train, gain_db, roll

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        x = torch.from_numpy(self.waves[i].astype(np.float32))
        if self.train:
            if self.roll:
                x = torch.roll(x, int(torch.randint(-SR // 2, SR // 2 + 1, (1,))))
            if self.gain_db:
                g = torch.randint(-self.gain_db, self.gain_db + 1, (1,)).item()
                x = x * (10 ** (g / 20))
        return x, int(self.labels[i])
