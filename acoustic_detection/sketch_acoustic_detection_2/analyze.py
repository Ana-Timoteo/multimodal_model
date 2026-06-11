"""
analyze.py — Pipeline simples: anotacoes → segmentos → imagens estilo Hall et al. 2025

Uso:
    python src/analyze.py                     # encontra automaticamente
    python src/analyze.py --save              # guarda PNGs em vez de mostrar
"""

import argparse
import json
import re
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# PARAMETROS
# ─────────────────────────────────────────────────────────────────────────────
SR          = 9603          # taxa de amostragem alvo
WIN_S       = 0.04          # janela STFT em segundos (igual ao paper)
FMIN        = 75            # corte inferior do eixo de frequencia (Hz)
FMAX        = 1500          # corte superior (Hz)
ZERO_PAD    = 4             # zero-padding na 2DFT (melhora resolucao)
SEG_DURATION = 1.0          # duracao do segmento de exemplo (segundos)

CLASSES_VALIDAS  = {"vespa", "abelha", "fundo"}
CLASSES_DESCARTAR = {"sobreposicao", "ruido_externo", "incerto"}

CLASS_COLOR = {"vespa": "#e63946", "abelha": "#f4a261", "fundo": "#457b9d"}

BASE = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# 1. LER ANOTACOES
# ─────────────────────────────────────────────────────────────────────────────

def ler_anotacoes(json_path: Path) -> list:
    """
    Le o JSON exportado do Label Studio.
    Retorna lista de dicts: {ficheiro, inicio_s, fim_s, classe}
    Descarta automaticamente classes invalidas e segmentos < 1s.
    """
    with open(json_path, encoding="utf-8") as f:
        tasks = json.load(f)

    anotacoes = []
    for task in tasks:
        # Nome do ficheiro de audio (remove prefixo UUID do Label Studio)
        audio_path = task.get("data", {}).get("audio", "")
        ficheiro = re.sub(r"^[0-9a-f]{8}-", "", Path(audio_path).name)

        results = task.get("annotations", [{}])[0].get("result", [])
        for r in results:
            val = r.get("value", {})
            if "start" not in val:
                continue
            labels = val.get("labels", [])
            if not labels:
                continue

            classe   = labels[0].strip().lower()
            inicio_s = float(val["start"])
            fim_s    = float(val["end"])
            duracao  = fim_s - inicio_s

            if classe in CLASSES_DESCARTAR:
                continue
            if classe not in CLASSES_VALIDAS:
                continue
            if duracao < SEG_DURATION:
                continue

            anotacoes.append({
                "ficheiro": ficheiro,
                "inicio_s": inicio_s,
                "fim_s":    fim_s,
                "classe":   classe,
            })

    print(f"  {len(anotacoes)} intervalos validos lidos de {json_path.name}")
    return anotacoes


# ─────────────────────────────────────────────────────────────────────────────
# 2. CARREGAR WAV E EXTRAIR SEGMENTOS
# ─────────────────────────────────────────────────────────────────────────────

def encontrar_wav(json_path: Path) -> Path | None:
    """Procura o WAV correspondente ao JSON nas pastas raw/."""
    with open(json_path, encoding="utf-8") as f:
        tasks = json.load(f)
    audio_ls = tasks[0].get("data", {}).get("audio", "")
    nome_base = re.sub(r"^[0-9a-f]{8}-", "", Path(audio_ls).name)
    nome_norm = re.sub(r"[\s_]+", "_", nome_base.lower())

    for split in ("test", "train"):
        for wav in (BASE / "data" / "raw" / split).glob("*.wav"):
            if re.sub(r"[\s_]+", "_", wav.name.lower()) == nome_norm:
                return wav
    return None


def extrair_segmento(y_full: np.ndarray, inicio_s: float, fim_s: float) -> np.ndarray:
    """
    Extrai SEG_DURATION segundos do meio de um intervalo anotado.
    Normaliza pelo pico.
    """
    meio   = (inicio_s + fim_s) / 2
    s      = int((meio - SEG_DURATION / 2) * SR)
    e      = s + int(SEG_DURATION * SR)
    s      = max(s, 0)
    e      = min(e, len(y_full))
    seg    = y_full[s:e].copy()
    peak   = np.max(np.abs(seg))
    return seg / peak if peak > 1e-6 else seg


def segmentos_por_classe(anotacoes: list, y_full: np.ndarray) -> dict:
    """
    Para cada classe, devolve o segmento de exemplo do intervalo mais longo.
    {classe: array_de_audio}
    """
    # Ordena por duracao (descrescente) para pegar o mais longo primeiro
    por_classe = {}
    for ann in sorted(anotacoes, key=lambda x: x["fim_s"] - x["inicio_s"], reverse=True):
        classe = ann["classe"]
        if classe not in por_classe:
            seg = extrair_segmento(y_full, ann["inicio_s"], ann["fim_s"])
            if len(seg) >= int(SEG_DURATION * SR * 0.9):   # pelo menos 90% de 1s
                por_classe[classe] = seg
    return por_classe


# ─────────────────────────────────────────────────────────────────────────────
# 3. CALCULAR 2DFT (metodo do paper)
# ─────────────────────────────────────────────────────────────────────────────

def calcular_2dft(y: np.ndarray) -> tuple:
    """
    Hall et al. 2025:
      1. STFT com janelas de WIN_S segundos
      2. Corte vertical: FMIN a FMAX Hz
      3. FFT de cada linha horizontal (eixo tempo) com zero-padding x ZERO_PAD
      4. Normaliza pelo maximo

    Retorna: (imagem_2d, eixo_frequencia, eixo_repeticao)
    """
    win_len = int(WIN_S * SR)          # amostras por janela STFT
    hop_len = win_len // 2

    # Spectrogram de amplitude
    D = np.abs(librosa.stft(y, n_fft=win_len, hop_length=hop_len, window="hann"))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=win_len)

    # Corte de frequencia
    mask = (freqs >= FMIN) & (freqs <= FMAX)
    D    = D[mask, :]
    f_ax = freqs[mask]

    # FFT ao longo do tempo (com zero-padding para melhor resolucao)
    n_pad = D.shape[1] * ZERO_PAD
    D_fft = np.abs(np.fft.rfft(D, n=n_pad, axis=1))

    # Eixo de taxa de repeticao (Hz)
    frame_rate = SR / hop_len
    rep_ax = np.fft.rfftfreq(n_pad, d=1.0 / frame_rate)

    # Normaliza
    mx = D_fft.max()
    if mx > 1e-10:
        D_fft /= mx

    return D_fft, f_ax, rep_ax


# ─────────────────────────────────────────────────────────────────────────────
# 4. FIGURA ESTILO PAPER (Fig. 2 / Fig. 3 de Hall et al. 2025)
# ─────────────────────────────────────────────────────────────────────────────

def figura_paper(exemplos: dict, titulo: str = "") -> plt.Figure:
    """
    3 paineis por classe (coluna):
      - Forma de onda
      - Spectrogram (0-FMAX Hz, janelas WIN_S)
      - 2DFT (FMIN-FMAX Hz vs taxa de repeticao)
    """
    classes = list(exemplos.keys())
    n_cols  = len(classes)
    fig, axes = plt.subplots(3, n_cols, figsize=(6 * n_cols, 9))
    if n_cols == 1:
        axes = axes.reshape(3, 1)

    fig.suptitle(titulo or "Extracao de Features — Estilo Hall et al. 2025",
                 fontsize=13, fontweight="bold")

    win_len = int(WIN_S * SR)
    hop_len = win_len // 2
    labels_rows = ["Forma de Onda", f"Spectrogram\n(0-{FMAX} Hz)", "2DFT"]

    for col, classe in enumerate(classes):
        y     = exemplos[classe]
        color = CLASS_COLOR.get(classe, "#555555")
        t     = np.linspace(0, len(y) / SR, len(y))

        # ── Waveform ──────────────────────────────────────────────────────────
        ax = axes[0, col]
        ax.plot(t, y, lw=0.7, color=color)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(-1.15, 1.15)
        ax.set_title(classe.upper(), fontsize=12, fontweight="bold", color=color)
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
        if col == 0:
            ax.set_ylabel(labels_rows[0], fontsize=9)

        # ── Spectrogram ───────────────────────────────────────────────────────
        ax = axes[1, col]
        D    = np.abs(librosa.stft(y, n_fft=win_len, hop_length=hop_len))
        D_db = librosa.amplitude_to_db(D, ref=np.max)
        freqs_st = librosa.fft_frequencies(sr=SR, n_fft=win_len)
        times_st = librosa.frames_to_time(np.arange(D.shape[1]), sr=SR, hop_length=hop_len)

        f_mask = freqs_st <= FMAX
        ax.pcolormesh(times_st, freqs_st[f_mask], D_db[f_mask, :],
                      cmap="inferno", shading="auto", vmin=-60, vmax=0)
        ax.set_ylim(0, FMAX)
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
        if col == 0:
            ax.set_ylabel(labels_rows[1], fontsize=9)

        # Harmonicos da vespa (100-120 Hz, 200-250 Hz, 320-350 Hz)
        if classe == "vespa":
            for f_lo, f_hi in [(100, 120), (200, 250), (320, 350)]:
                ax.axhspan(f_lo, f_hi, color="cyan", alpha=0.2)

        # ── 2DFT ──────────────────────────────────────────────────────────────
        ax = axes[2, col]
        dft, f_ax, rep_ax = calcular_2dft(y)

        lim_rep = 20  # mostra ate 20 Hz no eixo de repeticao
        r_mask  = rep_ax <= lim_rep
        ax.pcolormesh(rep_ax[r_mask], f_ax, dft[:, r_mask],
                      cmap="inferno", shading="auto", vmin=0, vmax=1)
        ax.set_ylim(FMIN, FMAX)
        ax.set_xlim(0, lim_rep)

        # Zona 3-5 Hz — assinatura do pairar (Hall et al.)
        ax.axvspan(3, 5, color="cyan", alpha=0.25)
        ax.text(4, FMAX * 0.96, "3-5 Hz\n(pairar)", color="cyan",
                fontsize=7.5, ha="center", va="top", fontweight="bold")

        ax.set_xlabel("Taxa de Repeticao Espectral (Hz)", fontsize=9)
        if col == 0:
            ax.set_ylabel(labels_rows[2], fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--json", type=Path, default=None)
    p.add_argument("--wav",  type=Path, default=None)
    p.add_argument("--save", action="store_true", help="Guarda PNGs em models/")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    # -- Encontra JSON ---------------------------------------------------------
    json_path = args.json
    if json_path is None:
        candidatos = list((BASE / "data" / "annotations").rglob("*.json"))
        if not candidatos:
            print("[ERRO] Nenhum JSON encontrado em data/annotations/")
            raise SystemExit(1)
        json_path = candidatos[0]
        print(f"JSON encontrado: {json_path}")

    # -- Encontra WAV ----------------------------------------------------------
    wav_path = args.wav or encontrar_wav(json_path)
    if wav_path is None or not wav_path.exists():
        print("[ERRO] WAV nao encontrado. Usa --wav para especificar.")
        raise SystemExit(1)
    print(f"WAV  encontrado: {wav_path}")

    # -- Le anotacoes ----------------------------------------------------------
    print("\nA ler anotacoes...")
    anotacoes = ler_anotacoes(json_path)

    from collections import Counter
    contagens = Counter(a["classe"] for a in anotacoes)
    for classe, n in sorted(contagens.items()):
        total_s = sum(a["fim_s"] - a["inicio_s"] for a in anotacoes if a["classe"] == classe)
        print(f"  {classe:10s}: {n} intervalos | {total_s:.1f}s totais")

    # -- Carrega WAV -----------------------------------------------------------
    print(f"\nA carregar WAV...")
    y_full, _ = librosa.load(wav_path, sr=SR, mono=True)
    print(f"  {len(y_full)/SR:.1f}s a {SR} Hz")

    # -- Extrai segmentos de exemplo -------------------------------------------
    print("\nA extrair segmentos de exemplo (1s do meio de cada intervalo)...")
    exemplos = segmentos_por_classe(anotacoes, y_full)
    for classe, seg in exemplos.items():
        print(f"  {classe}: {len(seg)/SR:.2f}s extraidos")

    if not exemplos:
        print("[AVISO] Nenhum segmento disponivel.")
        raise SystemExit(0)

    # -- Gera figura -----------------------------------------------------------
    print("\nA gerar figura estilo Hall et al. 2025...")
    fig = figura_paper(exemplos, titulo=f"Hall et al. 2025 — {wav_path.stem}")

    if args.save:
        out = MODELS_DIR / "analise_hall_style.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        print(f"Guardado: {out}")
    else:
        plt.show()
