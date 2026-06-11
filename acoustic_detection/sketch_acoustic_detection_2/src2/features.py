"""
features.py — Extracção de features para detecção de Vespa velutina
  • PSD peak-valley (Herrera et al. 2023)  → shape (14,)
  • MFCC + Δ + ΔΔ                          → shape (52,)
  • Mel-spectrogram                         → shape (128, T)
  • 2D-FT espectral                         → shape (n_freq, n_rep)   [Hall et al. 2025]

build_feature_dataset() processa data/processed/{train,test}/ e guarda em data/features/
"""

from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import welch

# Configuração 
SR = 9603
N_SAMPLES = 1024
N_MELS = 128
N_FFT = 2048
HOP = 512
N_MFCC = 13

LABEL_MAP = {
    "vespa": 0,
    "abelha": 1,
    "fundo": 2,
}
N_CLASSES = 3

BASE = Path(__file__).resolve().parent.parent
DATA_PROC = BASE / "data" / "processed"
DATA_FEAT = BASE / "data" / "features"


# ── PSD (Herrera et al. 2023) ─────────────────────────────────────────────────

def _harmonic_product_spectrum(freqs: np.ndarray, psd: np.ndarray, n_harm: int = 4) -> float:
    """Estima a frequência fundamental F1 pelo produto harmónico espectral."""
    hps = psd.copy().astype(np.float64)
    for h in range(2, n_harm + 1):
        n = len(psd) // h
        hps[:n] *= psd[::h][:n]
        hps[n:] = 0.0
    f0_idx = int(np.argmax(hps[: len(psd) // n_harm]))
    return float(freqs[f0_idx])


def psd_peak_valley_feature(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Feature PSD de 14 valores (Herrera et al. 2023).
    [F1,P1, F2,P2, F3,P3, F4,P4, V1_f,V1_p, V2_f,V2_p, V3_f,V3_p]
    """
    freqs, psd = welch(y, fs=sr, nperseg=512, noverlap=256, window="hann")

    # F1 via HPS na faixa de batimento alar plausível
    mask_valid = (freqs >= 50) & (freqs <= 2000)
    f1 = _harmonic_product_spectrum(freqs[mask_valid], psd[mask_valid])

    # F1..F4: procura pico em redor de cada harmónico
    peaks = []
    for n in range(1, 5):
        target = f1 * n
        half_win = f1 * 0.4
        mask = (freqs >= target - half_win) & (freqs <= target + half_win)
        if not np.any(mask):
            peaks.append((target, 0.0))
            continue
        local = np.where(mask, psd, 0.0)
        idx = int(np.argmax(local))
        peaks.append((float(freqs[idx]), float(psd[idx])))

    # 3 vales entre picos consecutivos
    valleys = []
    for i in range(len(peaks) - 1):
        f_lo, f_hi = peaks[i][0], peaks[i + 1][0]
        mask = (freqs > f_lo) & (freqs < f_hi)
        if not np.any(mask):
            valleys.append(((f_lo + f_hi) / 2, 0.0))
            continue
        local = np.where(mask, psd, np.inf)
        idx = int(np.argmin(local))
        valleys.append((float(freqs[idx]), float(psd[idx])))

    feat = []
    for f, p in peaks:
        feat.extend([f, p])
    for f, p in valleys:
        feat.extend([f, p])

    return np.array(feat, dtype=np.float32)  # (14,)


# ── MFCC (Yazgaç et al.) ──────────────────────────────────────────────────────

def compute_mfcc(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    13 MFCCs medias + stds + medias delta + medias delta2 -> shape (52,)
    Para segmentos curtos (N_SAMPLES=1024) sao gerados apenas ~3 frames;
    a largura do delta e adaptada para ser sempre impar e <= n_frames.
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP)
    n_frames = mfcc.shape[1]
    # width deve ser impar, >= 3, e nao exceder n_frames
    w = min(9, n_frames)
    w = w if w % 2 == 1 else w - 1
    w = max(w, 1)
    delta  = librosa.feature.delta(mfcc, width=w)
    delta2 = librosa.feature.delta(mfcc, order=2, width=w)

    return np.concatenate([
        mfcc.mean(axis=1),    # 13
        mfcc.std(axis=1),     # 13
        delta.mean(axis=1),   # 13
        delta2.mean(axis=1),  # 13
    ]).astype(np.float32)     # (52,)


# ── Mel-spectrogram (Varma et al. 2021) ──────────────────────────────────────

def compute_melspec(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Mel-spectrogram em dB → shape (128, T).
    T ≈ 3 para segmentos de N_SAMPLES=1024 com HOP=512 e center=True.
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)  # (128, T)


# ── 2D-FT espectral (Hall et al. 2025) ───────────────────────────────────────

def compute_2dft(y: np.ndarray, sr: int = SR) -> np.ndarray:
    """
    Feature 2D-FT (Hall et al. 2025).
    Captura a modulação espectral a 3-5 Hz característica do voo pairante.

    Pipeline:
      1. STFT com janela de 0.04 s
      2. Corte do eixo de frequência para 75–1500 Hz
      3. FFT ao longo do eixo temporal de cada linha de frequência
      4. Normalização pelo máximo

    Retorna: shape (n_freq_bins, n_rep_bins)
    """
    win_len = int(0.04 * sr)   # ≈ 384 amostras a 9603 Hz
    hop_len = win_len // 2

    D = np.abs(
        librosa.stft(y, n_fft=win_len, hop_length=hop_len, window="hann")
    )  # (n_fft/2+1, T)

    freqs = librosa.fft_frequencies(sr=sr, n_fft=win_len)
    freq_mask = (freqs >= 75) & (freqs <= 1500)
    D = D[freq_mask, :]  # (n_freq_bins, T)

    # FFT ao longo do tempo → taxa de repetição espectral
    D_fft = np.abs(np.fft.rfft(D, axis=1))  # (n_freq_bins, n_rep_bins)

    max_val = D_fft.max()
    if max_val > 1e-10:
        D_fft /= max_val

    return D_fft.astype(np.float32)


# ── build_feature_dataset ─────────────────────────────────────────────────────

def _load_wavs_for_split(split: str) -> tuple:
    """
    Itera sobre data/processed/{split}/{classe}/*.wav
    Retorna (lista_de_arrays, lista_de_labels, lista_de_caminhos).
    """
    proc_dir = DATA_PROC / split
    arrays, labels, paths = [], [], []

    for classe, label in LABEL_MAP.items():
        class_dir = proc_dir / classe
        if not class_dir.exists():
            continue
        wav_files = sorted(class_dir.glob("*.wav"))
        if not wav_files:
            print(f"  [AVISO] Sem WAVs em {class_dir}")
            continue
        for wf in wav_files:
            try:
                y, _ = sf.read(wf, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                arrays.append(y)
                labels.append(label)
                paths.append(wf)
            except Exception as exc:
                print(f"  [ERRO] {wf.name}: {exc}")

    return arrays, labels, paths


def build_feature_dataset() -> None:
    """
    Processa data/processed/{train,test}/ e guarda em data/features/:
      • psd_features.csv
      • mfcc_features.csv
      • melspecs.npy + mel_labels.npy
      • 2dft.npy   + 2dft_labels.npy
    """
    psd_col_names = [
        "F1", "P1", "F2", "P2", "F3", "P3", "F4", "P4",
        "V1_f", "V1_p", "V2_f", "V2_p", "V3_f", "V3_p",
    ]

    for split in ("train", "test"):
        feat_dir = DATA_FEAT / split
        feat_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{'='*60}")
        print(f" Features — split: {split.upper()}")
        print(f"{'='*60}")

        arrays, labels, _ = _load_wavs_for_split(split)
        n = len(arrays)
        if n == 0:
            print(f"  Nenhum segmento encontrado em {DATA_PROC / split}.")
            continue
        print(f"  Total de segmentos: {n}")

        psd_rows, mfcc_rows = [], []
        mel_list, dft_list = [], []

        for i, (y, lab) in enumerate(zip(arrays, labels)):
            if (i + 1) % 500 == 0:
                print(f"    {i+1}/{n}...")

            psd_feat = psd_peak_valley_feature(y)
            mfcc_feat = compute_mfcc(y)
            mel = compute_melspec(y)
            dft = compute_2dft(y)

            psd_rows.append(np.append(psd_feat, lab))
            mfcc_rows.append(np.append(mfcc_feat, lab))
            mel_list.append(mel)
            dft_list.append(dft)

        # PSD CSV
        psd_arr = np.array(psd_rows)
        df_psd = pd.DataFrame(psd_arr, columns=psd_col_names + ["label"])
        df_psd["label"] = df_psd["label"].astype(int)
        df_psd.to_csv(feat_dir / "psd_features.csv", index=False)
        print(f"  Guardado: psd_features.csv  {psd_arr.shape}")

        # MFCC CSV
        mfcc_arr = np.array(mfcc_rows)
        mfcc_col_names = (
            [f"mfcc_mean_{i}" for i in range(N_MFCC)]
            + [f"mfcc_std_{i}" for i in range(N_MFCC)]
            + [f"delta_mean_{i}" for i in range(N_MFCC)]
            + [f"delta2_mean_{i}" for i in range(N_MFCC)]
            + ["label"]
        )
        df_mfcc = pd.DataFrame(mfcc_arr, columns=mfcc_col_names)
        df_mfcc["label"] = df_mfcc["label"].astype(int)
        df_mfcc.to_csv(feat_dir / "mfcc_features.csv", index=False)
        print(f"  Guardado: mfcc_features.csv  {mfcc_arr.shape}")

        # Mel-specs .npy
        # Todos os segmentos têm o mesmo T (≈3 frames com HOP=512, N_FFT=2048, N=1024)
        mel_arr = np.stack(mel_list, axis=0)          # (N, 128, T)
        mel_lab = np.array(labels, dtype=np.int64)
        np.save(feat_dir / "melspecs.npy", mel_arr)
        np.save(feat_dir / "mel_labels.npy", mel_lab)
        print(f"  Guardado: melspecs.npy  {mel_arr.shape}")

        # 2DFT .npy
        dft_arr = np.stack(dft_list, axis=0)          # (N, n_freq, n_rep)
        dft_lab = np.array(labels, dtype=np.int64)
        np.save(feat_dir / "2dft.npy", dft_arr)
        np.save(feat_dir / "2dft_labels.npy", dft_lab)
        print(f"  Guardado: 2dft.npy  {dft_arr.shape}")

    print("\nbuild_feature_dataset() concluído.")


if __name__ == "__main__":
    build_feature_dataset()
