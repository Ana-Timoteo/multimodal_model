"""
explore.py — Inspecção visual de anotações e features extraídas
Mostra: timeline de anotações, sobreposições, e features por classe.

Uso:
  python src/explore.py --json "data/annotations/test/Recording_1_ shotgun.json"
                        --wav  "data/raw/test/Recording_1_ shotgun.wav"

  # Sem argumentos: tenta encontrar automaticamente
  python src/explore.py
"""

import argparse
import json
import re
import sys
from pathlib import Path

import librosa
import librosa.display
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
from features import compute_2dft, compute_melspec, compute_mfcc, psd_peak_valley_feature

# ── Constantes ────────────────────────────────────────────────────────────────
SR = 9603
N_SAMPLES = 1024

LABEL_MAP = {"vespa": 0, "abelha": 1, "fundo": 2}
DISCARD_CLASSES = {"sobreposicao", "ruido_externo", "incerto"}
ALL_CLASSES = set(LABEL_MAP) | DISCARD_CLASSES

CLASS_COLOR = {
    "vespa":          "#e63946",
    "abelha":         "#f4a261",
    "fundo":          "#457b9d",
    "sobreposicao":   "#9c27b0",
    "ruido_externo":  "#795548",
    "incerto":        "#9e9e9e",
    "overlap":        "#ff1744",
}

BASE = Path(__file__).resolve().parent.parent


# ── Leitura do JSON (sem filtros, para visualização completa) ─────────────────

def _strip_ls_prefix(name: str) -> str:
    """Remove o prefixo UUID que o Label Studio adiciona: 'xxxxxxxx-nome.wav' → 'nome.wav'"""
    return re.sub(r"^[0-9a-f]{8}-", "", name)


def _normalize_name(name: str) -> str:
    """Normaliza para comparação: minúsculas, espaços e underscores equivalentes."""
    return re.sub(r"[\s_]+", "_", name.strip().lower())


def _find_wav(raw_dir: Path, ls_audio_field: str) -> Path | None:
    """
    Tenta encontrar o WAV correcto dado o campo audio do Label Studio.
    Estratégia:
      1. Usa o basename tal como está
      2. Remove prefixo UUID
      3. Correspondência fuzzy (normaliza espaços/underscores)
    """
    candidates = list(raw_dir.rglob("*.wav"))
    basename = Path(ls_audio_field).name
    stripped = _strip_ls_prefix(basename)

    for c in candidates:
        if c.name == basename or c.name == stripped:
            return c

    norm_stripped = _normalize_name(stripped)
    for c in candidates:
        if _normalize_name(c.name) == norm_stripped:
            return c

    return None


def load_json_raw(json_path: Path) -> tuple:
    """
    Lê o JSON do Label Studio sem filtros.
    Retorna:
        records  — lista de dicts com todos os intervalos anotados
        ls_audio — valor do campo data.audio (para matching de ficheiro)
        duration — duração total do áudio (original_length do primeiro result)
    """
    with open(json_path, encoding="utf-8") as fh:
        tasks = json.load(fh)

    records = []
    ls_audio = ""
    duration = 0.0

    for task in tasks:
        ls_audio = task.get("data", {}).get("audio", "")
        results = task.get("annotations", [{}])[0].get("result", [])

        for r in results:
            val = r.get("value", {})
            if "start" not in val or "end" not in val:
                continue
            labels = val.get("labels", [])
            if not labels:
                continue
            classe = labels[0].strip().lower()
            inicio = float(val["start"])
            fim = float(val["end"])
            if duration == 0.0:
                duration = float(val.get("original_length", 0.0))
            records.append({"inicio_s": inicio, "fim_s": fim, "classe": classe})

    return records, ls_audio, duration


# ── Detecção de sobreposições ─────────────────────────────────────────────────

def find_overlaps(records: list) -> list:
    """Retorna pares de intervalos que se sobrepõem no tempo."""
    overlaps = []
    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            a, b = records[i], records[j]
            start = max(a["inicio_s"], b["inicio_s"])
            end = min(a["fim_s"], b["fim_s"])
            if start < end:
                overlaps.append({
                    "start": start, "end": end,
                    "classe_a": a["classe"], "classe_b": b["classe"],
                    "duracao": end - start,
                })
    return overlaps


# ── Extracção de um segmento de exemplo por classe ────────────────────────────

def get_example_segments(records: list, y_full: np.ndarray, overlaps: list) -> dict:
    """
    Para cada classe válida, extrai a primeira janela de N_SAMPLES
    de um intervalo que não se sobreponha com outro.
    """
    overlap_ranges = [(o["start"], o["end"]) for o in overlaps]

    def is_overlapping(rec):
        for ov_s, ov_e in overlap_ranges:
            if rec["inicio_s"] < ov_e and rec["fim_s"] > ov_s:
                return True
        return False

    examples = {}
    for rec in records:
        classe = rec["classe"]
        if classe not in LABEL_MAP or classe in examples:
            continue
        if is_overlapping(rec):
            continue
        duracao = rec["fim_s"] - rec["inicio_s"]
        if duracao < N_SAMPLES / SR:
            continue
        s = int(rec["inicio_s"] * SR)
        e = s + N_SAMPLES
        if e > len(y_full):
            continue
        seg = y_full[s:e].copy()
        peak = np.max(np.abs(seg))
        if peak > 1e-6:
            seg /= peak
        examples[classe] = seg

    return examples


# ── Figuras ───────────────────────────────────────────────────────────────────

def plot_timeline(records: list, overlaps: list, duration: float, json_name: str) -> plt.Figure:
    """Figura 1: waveform + timeline de anotações coloridas."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 4),
                             gridspec_kw={"height_ratios": [0.3, 0.7]})
    fig.suptitle(f"Anotações — {json_name}", fontsize=13, fontweight="bold")

    # ── Linha de tempo (barra de cores) ──────────────────────────────────────
    ax_ann = axes[0]
    ax_ann.set_xlim(0, duration)
    ax_ann.set_ylim(0, 1)
    ax_ann.set_yticks([])
    ax_ann.set_xlabel("")
    ax_ann.set_title("Timeline de Anotações", fontsize=10)

    bar_y = {"vespa": 0.6, "abelha": 0.3, "fundo": 0.0,
             "sobreposicao": 0.9, "ruido_externo": 0.9, "incerto": 0.9}
    bar_h = 0.28

    for rec in records:
        c = rec["classe"]
        y_pos = bar_y.get(c, 0.5)
        color = CLASS_COLOR.get(c, "#cccccc")
        ax_ann.barh(y_pos, rec["fim_s"] - rec["inicio_s"],
                    left=rec["inicio_s"], height=bar_h,
                    color=color, alpha=0.8, edgecolor="white", linewidth=0.3)

    # Marca sobreposições com hachura vermelha
    for ov in overlaps:
        ax_ann.axvspan(ov["start"], ov["end"],
                       ymin=0, ymax=1, color="#ff1744", alpha=0.25, zorder=5)
        ax_ann.text((ov["start"] + ov["end"]) / 2, 0.95,
                    "!!", ha="center", va="top", fontsize=8, color="#ff1744", zorder=6)

    legend_handles = [
        mpatches.Patch(color=CLASS_COLOR[c], label=c)
        for c in ["vespa", "abelha", "fundo", "sobreposicao", "ruido_externo", "incerto"]
    ]
    legend_handles.append(mpatches.Patch(color="#ff1744", alpha=0.4, label="sobreposição temporal ⚠"))
    ax_ann.legend(handles=legend_handles, loc="upper right",
                  fontsize=7, ncol=4, framealpha=0.8)

    # ── Waveform completa ────────────────────────────────────────────────────
    ax_wav = axes[1]
    ax_wav.set_title("Forma de Onda Completa", fontsize=10)
    ax_wav.set_xlabel("Tempo (s)")
    ax_wav.set_ylabel("Amplitude")

    # Vamos so mostrar o eixo sem a waveform se o WAV nao foi carregado
    # (a funcao caller adiciona a waveform depois se necessario)
    ax_wav.set_xlim(0, duration)
    ax_wav.text(0.5, 0.5, "(WAV não carregado ainda)",
                ha="center", va="center", transform=ax_wav.transAxes,
                fontsize=9, color="grey", style="italic")

    fig.tight_layout()
    return fig, ax_wav


def add_waveform(ax, y_full: np.ndarray, sr: int = SR):
    """Adiciona o waveform real ao eixo da figura de timeline."""
    ax.cla()
    ax.set_title("Forma de Onda Completa", fontsize=10)
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Amplitude")
    times = np.linspace(0, len(y_full) / sr, len(y_full))
    ax.plot(times, y_full, lw=0.4, color="#1a1a2e", alpha=0.8)
    ax.set_xlim(0, len(y_full) / sr)


def plot_features(examples: dict) -> plt.Figure:
    """
    Figura 2: grid de features por classe.
    Colunas: Waveform | Mel-spec | PSD (picos marcados) | 2D-FT
    """
    classes_found = [c for c in LABEL_MAP if c in examples]
    n_rows = len(classes_found)
    if n_rows == 0:
        print("[AVISO] Nenhum segmento de exemplo disponível para plot de features.")
        return None

    n_cols = 4
    fig = plt.figure(figsize=(16, 3.8 * n_rows))
    fig.suptitle("Features por Classe (1ª janela disponível)", fontsize=13, fontweight="bold")
    outer = gridspec.GridSpec(n_rows, n_cols, figure=fig, hspace=0.55, wspace=0.35)

    col_titles = ["Forma de Onda", "Mel-Spectrogram (dB)", "PSD + Picos F1–F4", "2D-FT Espectral"]

    for row_idx, classe in enumerate(classes_found):
        seg = examples[classe]
        color = CLASS_COLOR[classe]

        # ── Waveform ──────────────────────────────────────────────────────
        ax = fig.add_subplot(outer[row_idx, 0])
        t = np.linspace(0, N_SAMPLES / SR * 1000, N_SAMPLES)
        ax.plot(t, seg, lw=0.8, color=color)
        ax.set_xlim(t[0], t[-1])
        ax.set_xlabel("Tempo (ms)" if row_idx == n_rows - 1 else "")
        ax.set_ylabel(f"{classe}\nAmplitude", fontsize=9)
        if row_idx == 0:
            ax.set_title(col_titles[0], fontsize=10)

        # ── Mel-spectrogram ───────────────────────────────────────────────
        ax = fig.add_subplot(outer[row_idx, 1])
        mel = compute_melspec(seg)         # (128, T)
        librosa.display.specshow(mel, sr=SR, hop_length=512,
                                 x_axis="time", y_axis="mel", ax=ax, cmap="magma")
        ax.set_xlabel("Tempo (s)" if row_idx == n_rows - 1 else "")
        ax.set_ylabel("")
        if row_idx == 0:
            ax.set_title(col_titles[1], fontsize=10)

        # ── PSD + picos ───────────────────────────────────────────────────
        ax = fig.add_subplot(outer[row_idx, 2])
        from scipy.signal import welch
        freqs, psd = welch(seg, fs=SR, nperseg=512, noverlap=256, window="hann")
        ax.semilogy(freqs, psd, lw=0.9, color=color, alpha=0.85)

        # Marca F1–F4 e vales extraídos pela feature function
        feat = psd_peak_valley_feature(seg)
        peak_freqs = feat[0::2][:4]   # F1,F2,F3,F4
        peak_pows  = feat[1::2][:4]   # P1,P2,P3,P4
        val_freqs  = feat[8::2][:3]   # V1_f, V2_f, V3_f
        val_pows   = feat[9::2][:3]   # V1_p, V2_p, V3_p

        ax.scatter(peak_freqs, peak_pows, marker="^", s=50,
                   color="#e63946", zorder=5, label="Picos F1-F4")
        ax.scatter(val_freqs, val_pows, marker="v", s=40,
                   color="#1a1a2e", zorder=5, label="Vales")
        for i, (ff, fp) in enumerate(zip(peak_freqs, peak_pows)):
            ax.annotate(f"F{i+1}\n{ff:.0f}Hz", (ff, fp),
                        textcoords="offset points", xytext=(4, 6),
                        fontsize=6.5, color="#e63946")
        ax.set_xlim(0, 2000)
        ax.set_xlabel("Frequência (Hz)" if row_idx == n_rows - 1 else "")
        ax.set_ylabel("PSD")
        if row_idx == 0:
            ax.set_title(col_titles[2], fontsize=10)
        ax.legend(fontsize=6.5, loc="upper right")

        # ── 2D-FT ─────────────────────────────────────────────────────────
        ax = fig.add_subplot(outer[row_idx, 3])
        dft = compute_2dft(seg)            # (n_freq, n_rep)
        # Calcula eixos para anotação
        win_len = int(0.04 * SR)
        freqs_dft = librosa.fft_frequencies(sr=SR, n_fft=win_len)
        mask = (freqs_dft >= 75) & (freqs_dft <= 1500)
        f_axis = freqs_dft[mask]
        hop_len = win_len // 2
        # Taxa de repetição em Hz para cada bin rfft
        n_frames_approx = dft.shape[1]
        frame_rate = SR / hop_len
        rep_freqs = np.fft.rfftfreq(
            # Estima o numero de frames usado
            int(np.round((n_frames_approx - 1) * 2)),
            d=1.0 / frame_rate
        )[:dft.shape[1]]

        extent = [
            rep_freqs[0] if len(rep_freqs) else 0,
            rep_freqs[-1] if len(rep_freqs) else dft.shape[1],
            f_axis[0] if len(f_axis) else 75,
            f_axis[-1] if len(f_axis) else 1500,
        ]
        ax.imshow(dft, aspect="auto", origin="lower",
                  extent=extent, cmap="viridis", vmin=0, vmax=1)
        ax.set_xlabel("Taxa de Repetição (Hz)" if row_idx == n_rows - 1 else "")
        ax.set_ylabel("Frequência (Hz)")
        # Marca zona 3-5 Hz (Hall et al. 2025)
        ax.axvspan(3, 5, color="white", alpha=0.15, linestyle="--")
        ax.text(4, f_axis[-1] * 0.95 if len(f_axis) else 1400,
                "3–5 Hz", color="white", fontsize=7, ha="center", va="top")
        if row_idx == 0:
            ax.set_title(col_titles[3], fontsize=10)

    return fig


def print_summary(records: list, overlaps: list) -> None:
    print("\n" + "=" * 60)
    print(" RESUMO DAS ANOTAÇÕES")
    print("=" * 60)

    from collections import Counter
    counts = Counter(r["classe"] for r in records)
    durations = {}
    for r in records:
        durations[r["classe"]] = durations.get(r["classe"], 0.0) + (r["fim_s"] - r["inicio_s"])

    print(f"  Total de intervalos anotados: {len(records)}")
    for classe in sorted(counts):
        n = counts[classe]
        d = durations[classe]
        valid = "(válida)" if classe in LABEL_MAP else "(descartada)"
        est_janelas = int(d * SR / N_SAMPLES)
        print(f"  {classe:18s}: {n:3d} intervalo(s)  |  {d:7.1f}s  |  "
              f"~{est_janelas} janelas de {N_SAMPLES} amostras  {valid}")

    if overlaps:
        print(f"\n  [!] {len(overlaps)} sobreposicao(oes) temporal detetada(s):")
        for ov in overlaps:
            print(f"       {ov['classe_a']} x {ov['classe_b']:12s}  "
                  f"{ov['start']:.1f}s - {ov['end']:.1f}s  "
                  f"({ov['duracao']:.1f}s)")
        print("     -> Estes intervalos serao descartados no preprocess.py")
    else:
        print("\n  Sem sobreposições temporais detectadas.")

    print("=" * 60 + "\n")


# ── Figura estilo Hall et al. 2025 (Fig. 2 / Fig. 3 do paper) ────────────────

def _get_1s_example(records: list, y_full: np.ndarray, classe: str, overlaps: list) -> np.ndarray | None:
    """
    Extrai o primeiro segmento de 1 segundo de um intervalo puro da classe dada.
    Usa o meio do intervalo para evitar transicoes.
    """
    overlap_ranges = [(o["start"], o["end"]) for o in overlaps]

    def is_overlapping(rec):
        for ov_s, ov_e in overlap_ranges:
            if rec["inicio_s"] < ov_e and rec["fim_s"] > ov_s:
                return True
        return False

    for rec in records:
        if rec["classe"] != classe:
            continue
        if is_overlapping(rec):
            continue
        duracao = rec["fim_s"] - rec["inicio_s"]
        if duracao < 1.0:
            continue
        # Tira 1 segundo do meio do intervalo
        meio = (rec["inicio_s"] + rec["fim_s"]) / 2
        s = int((meio - 0.5) * SR)
        e = s + SR  # exatamente 1 segundo
        if s < 0 or e > len(y_full):
            continue
        seg = y_full[s:e].copy()
        peak = np.max(np.abs(seg))
        if peak > 1e-6:
            seg /= peak
        return seg
    return None


def _compute_2dft_1s(y: np.ndarray, sr: int = SR, zero_pad: int = 4) -> tuple:
    """
    2DFT para um segmento de 1 segundo, seguindo Hall et al. 2025.
    - Janelas de 0.04s
    - Corte 75-1500 Hz no eixo vertical
    - FFT ao longo do tempo com zero-padding x4 (melhora resolucao)
    Retorna (dft_2d, f_axis, rep_axis)
    """
    win_len = int(0.04 * sr)   # 384 amostras a 9603 Hz
    hop_len = win_len // 2     # 192

    D = np.abs(librosa.stft(y, n_fft=win_len, hop_length=hop_len, window="hann"))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=win_len)

    freq_mask = (freqs >= 75) & (freqs <= 1500)
    D_crop = D[freq_mask, :]         # (n_freq_bins, n_frames)
    f_axis = freqs[freq_mask]

    n_frames = D_crop.shape[1]
    n_fft_time = n_frames * zero_pad  # zero-padding x4

    D_fft = np.abs(np.fft.rfft(D_crop, n=n_fft_time, axis=1))

    # Eixo de taxa de repeticao (Hz)
    frame_rate = sr / hop_len        # ~50 Hz
    rep_axis = np.fft.rfftfreq(n_fft_time, d=1.0 / frame_rate)

    # Normaliza pelo maximo
    max_val = D_fft.max()
    if max_val > 1e-10:
        D_fft /= max_val

    return D_fft, f_axis, rep_axis


def plot_hall_style(examples_1s: dict, sr: int = SR) -> plt.Figure:
    """
    Replica a Fig. 2/3 de Hall et al. 2025.
    3 paineis por classe (coluna):
      Linha 1: Forma de onda (1 segundo)
      Linha 2: Spectrogram (0-1500 Hz, 0.04s janelas)  -- como o paper
      Linha 3: 2DFT (75-1500 Hz vs taxa de repeticao)
    """
    classes_found = [c for c in LABEL_MAP if c in examples_1s]
    n_cols = len(classes_found)
    if n_cols == 0:
        return None

    fig, axes = plt.subplots(3, n_cols, figsize=(6.5 * n_cols, 10))
    if n_cols == 1:
        axes = axes.reshape(3, 1)

    fig.suptitle(
        "Visualizacao estilo Hall et al. 2025  (segmentos de 1 segundo)",
        fontsize=13, fontweight="bold"
    )

    win_len = int(0.04 * sr)
    hop_len = win_len // 2

    for col, classe in enumerate(classes_found):
        y = examples_1s[classe]
        color = CLASS_COLOR[classe]
        t = np.linspace(0, 1.0, len(y))

        # ── Linha 1: Forma de onda ────────────────────────────────────────────
        ax = axes[0, col]
        ax.plot(t, y, lw=0.6, color=color)
        ax.set_xlim(0, 1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_title(f"{classe.upper()}", fontsize=12, fontweight="bold", color=color)
        ax.set_ylabel("Amplitude" if col == 0 else "")
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
        if col == 0:
            ax.text(-0.18, 0.5, "Forma de onda", va="center", ha="center",
                    rotation=90, transform=ax.transAxes, fontsize=10, fontstyle="italic")

        # ── Linha 2: Spectrogram ──────────────────────────────────────────────
        ax = axes[1, col]
        D = np.abs(librosa.stft(y, n_fft=win_len, hop_length=hop_len, window="hann"))
        D_db = librosa.amplitude_to_db(D, ref=np.max)
        freqs_stft = librosa.fft_frequencies(sr=sr, n_fft=win_len)
        times_stft = librosa.frames_to_time(
            np.arange(D.shape[1]), sr=sr, hop_length=hop_len
        )
        # Cortar a 1500 Hz como no paper
        f_mask = freqs_stft <= 1500
        ax.pcolormesh(
            times_stft, freqs_stft[f_mask], D_db[f_mask, :],
            cmap="inferno", shading="auto", vmin=-60, vmax=0
        )
        ax.set_ylim(0, 1500)
        ax.set_ylabel("Frequencia (Hz)" if col == 0 else "")
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
        # Marca harmonicos da vespa (100-120 Hz e 200-250 Hz)
        if classe == "vespa":
            for f_lo, f_hi, lbl in [(100, 120, "F1"), (200, 250, "F2"), (320, 350, "F3")]:
                ax.axhspan(f_lo, f_hi, color="cyan", alpha=0.18)
                ax.text(0.98, (f_lo + f_hi) / 2, lbl, color="cyan",
                        fontsize=7, ha="right", va="center",
                        transform=ax.get_yaxis_transform())
        if col == 0:
            ax.text(-0.18, 0.5, "Spectrogram", va="center", ha="center",
                    rotation=90, transform=ax.transAxes, fontsize=10, fontstyle="italic")

        # ── Linha 3: 2DFT ────────────────────────────────────────────────────
        ax = axes[2, col]
        dft_2d, f_axis, rep_axis = _compute_2dft_1s(y, sr)

        # Limita x ate 20 Hz (zona de interesse)
        rep_mask = rep_axis <= 20
        ax.pcolormesh(
            rep_axis[rep_mask], f_axis,
            dft_2d[:, rep_mask],
            cmap="inferno", shading="auto", vmin=0, vmax=1
        )
        ax.set_ylim(75, 1500)
        ax.set_xlim(0, 20)

        # Zona 3-5 Hz (modulacao do pairar, Hall et al. 2025)
        ax.axvspan(3, 5, color="cyan", alpha=0.2, label="3-5 Hz (pairar)")
        ax.text(4, 1450, "3-5 Hz", color="cyan", fontsize=8,
                ha="center", va="top", fontweight="bold")

        ax.set_xlabel("Taxa de Repeticao Espectral (Hz)")
        ax.set_ylabel("Frequencia (Hz)" if col == 0 else "")
        if col == 0:
            ax.text(-0.18, 0.5, "2DFT", va="center", ha="center",
                    rotation=90, transform=ax.transAxes, fontsize=10, fontstyle="italic")

    fig.tight_layout(rect=[0.04, 0, 1, 0.96])
    return fig


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Inspecção de anotações e features")
    p.add_argument("--json", type=Path, default=None, help="Caminho para o JSON do Label Studio")
    p.add_argument("--wav", type=Path, default=None, help="Caminho para o WAV correspondente")
    p.add_argument("--save", action="store_true", help="Guardar figuras em models/ em vez de mostrar")
    return p.parse_args()


def _auto_find(split: str = "test") -> tuple:
    """Tenta encontrar automaticamente o primeiro JSON e o WAV correspondente."""
    ann_dir = BASE / "data" / "annotations" / split
    raw_dir = BASE / "data" / "raw" / split

    json_files = sorted(ann_dir.glob("*.json"))
    if not json_files:
        return None, None

    json_path = json_files[0]
    _, ls_audio, _ = load_json_raw(json_path)
    wav_path = _find_wav(raw_dir, ls_audio)

    # Tenta em train se não encontrou em test
    if wav_path is None:
        wav_path = _find_wav(BASE / "data" / "raw" / "train", ls_audio)

    return json_path, wav_path


if __name__ == "__main__":
    args = parse_args()

    # ── Localiza ficheiros ────────────────────────────────────────────────────
    json_path = args.json
    wav_path = args.wav

    if json_path is None:
        print("Nenhum JSON especificado. A tentar encontrar automaticamente...")
        json_path, wav_path = _auto_find("test")
        if json_path is None:
            json_path, wav_path = _auto_find("train")
        if json_path is None:
            print("[ERRO] Não foi encontrado nenhum JSON em data/annotations/")
            sys.exit(1)

    if not json_path.exists():
        print(f"[ERRO] JSON não encontrado: {json_path}")
        sys.exit(1)

    print(f"JSON : {json_path}")

    # ── Lê anotações (sem filtros) ────────────────────────────────────────────
    records, ls_audio, duration = load_json_raw(json_path)

    # ── Resolve WAV ───────────────────────────────────────────────────────────
    if wav_path is None:
        # Determina o split a partir do caminho do JSON
        split_guess = "test" if "test" in str(json_path) else "train"
        raw_dir = BASE / "data" / "raw" / split_guess
        wav_path = _find_wav(raw_dir, ls_audio)
        if wav_path is None:
            # Tenta no outro split
            other = "train" if split_guess == "test" else "test"
            wav_path = _find_wav(BASE / "data" / "raw" / other, ls_audio)

    if wav_path and wav_path.exists():
        print(f"WAV  : {wav_path}")
    else:
        print(f"[AVISO] WAV não encontrado para: {Path(ls_audio).name}")
        print("         Continua sem waveform. Usa --wav para especificar o caminho.")
        wav_path = None

    # ── Sumário ───────────────────────────────────────────────────────────────
    overlaps = find_overlaps(records)
    print_summary(records, overlaps)

    # ── Figura 1: Timeline ────────────────────────────────────────────────────
    fig1, ax_wav_slot = plot_timeline(records, overlaps, duration, json_path.name)

    y_full = None
    if wav_path:
        print(f"A carregar WAV ({wav_path.name})...")
        y_full, _ = librosa.load(wav_path, sr=SR, mono=True)
        print(f"  Duração: {len(y_full)/SR:.1f}s  |  {len(y_full)} amostras  |  SR={SR} Hz")
        add_waveform(ax_wav_slot, y_full)

    # ── Figura 2: Features por classe ─────────────────────────────────────────
    fig2 = None
    if y_full is not None:
        print("A extrair segmentos de exemplo e calcular features...")
        examples = get_example_segments(records, y_full, overlaps)

        if examples:
            for c, seg in examples.items():
                print(f"  {c}: segmento extraído ({len(seg)} amostras)")
            fig2 = plot_features(examples)
        else:
            print("[AVISO] Não foi possível extrair segmentos limpos (sem sobreposição).")

    # ── Figura 3: Estilo Hall et al. 2025 (segmentos de 1 segundo) ───────────
    fig3 = None
    if y_full is not None:
        print("A extrair segmentos de 1 segundo para visualizacao estilo paper...")
        examples_1s = {}
        for classe in LABEL_MAP:
            seg = _get_1s_example(records, y_full, classe, overlaps)
            if seg is not None:
                examples_1s[classe] = seg
                print(f"  {classe}: 1s extraido (meio do intervalo mais longo)")
            else:
                print(f"  {classe}: sem intervalo limpo de 1s disponivel")

        if examples_1s:
            fig3 = plot_hall_style(examples_1s)

    # ── Guarda ou mostra ──────────────────────────────────────────────────────
    out_dir = BASE / "models"
    out_dir.mkdir(exist_ok=True)

    if args.save:
        p1 = out_dir / "explore_timeline.png"
        fig1.savefig(p1, dpi=150, bbox_inches="tight")
        print(f"Guardado: {p1}")
        if fig2:
            p2 = out_dir / "explore_features.png"
            fig2.savefig(p2, dpi=150, bbox_inches="tight")
            print(f"Guardado: {p2}")
        if fig3:
            p3 = out_dir / "explore_hall_style.png"
            fig3.savefig(p3, dpi=150, bbox_inches="tight")
            print(f"Guardado: {p3}")
    else:
        plt.show()
