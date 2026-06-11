"""
detect.py
=========
Tradução de `CCP.m` + `test_recordings.m`.

Dado o modelo treinado (dfa_model.npz + masks.npz), testa uma gravação:
  1) Desliza uma janela de 1 s (salto de 1 s, como increment_shift=round(S_R*1)).
  2) Para cada segundo: 2DFT -> corta linhas 4:60 -> normaliza pela amplitude
     (max da coluna 0 da 2DFT CORTADA, fiel ao CCP.m) -> produto interno (CCP)
     com cada imagem discriminante -> (df_x, df_y).
  3) Classifica cada ponto por ponto-em-polígono nas 4 máscaras.
  4) Decisão final: há vespa se algum segundo cair (só) na máscara da vespa.

Uso:
    python detect.py "audio/29-06-23.wav"
    python detect.py "audio/29-06-23.wav" --start 906 --end 915
(--start/--end em segundos; por omissão analisa o ficheiro todo)
"""

import argparse
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

#from coimbra_exemplo.two_dft import two_d_ft, CROP, SR, MF, TR
from two_dft import two_dft, CROP, SR, MF, TR
from masking import in_polygon


def ccp_scores(signal, sr, new_dfa, new_dfa2):
    """Desliza 1 s e devolve df_x, df_y por segundo (fiel ao CCP.m)."""
    spec1 = new_dfa.flatten(order="F")
    spec2 = new_dfa2.flatten(order="F")
    step = int(round(sr * 1.0))     # salto de 1 s
    win = int(round(sr * 1.0))      # janela de 1 s
    df_x, df_y, idx = [], [], []
    for s in range(0, len(signal) - win, step):
        section = signal[s:s + win]
        _, tdft, _ = two_dft(section, MF=MF, tr=TR, sr=sr)
        tdft_c = np.abs(tdft[CROP, :])
        scaled = tdft_c / tdft_c[:, 0].max()        # max da coluna 0 cortada
        v = scaled.flatten(order="F")
        df_x.append(float(v @ spec1))
        df_y.append(float(v @ spec2))
        idx.append(s)
    return np.array(df_x), np.array(df_y), np.array(idx)


def classify(df_x, df_y, masks):
    """Classifica cada ponto. Vespa exige estar SÓ na máscara da vespa."""
    inside = {c: in_polygon(df_x, df_y, p) for c, p in masks.items()}
    labels = []
    for i in range(len(df_x)):
        h, b, w, s = (inside["vespa"][i], inside["abelha"][i],
                      inside["inverno"][i], inside["verao"][i])
        if h and not (b or w or s):
            labels.append("vespa")
        elif b and not (h or w or s):
            labels.append("abelha")
        elif w and not (h or b or s):
            labels.append("inverno")
        elif s and not (h or b or w):
            labels.append("verao")
        else:
            labels.append("nenhuma")
    return np.array(labels)

# programa principal: carrega modelo, calcula df_x/df_y, classifica, imprime resultados
def run(wav_path, start=None, end=None, plot=True):
    data, sr = sf.read(wav_path, always_2d=True)
    sig = data[:, 0].astype(np.float64)
    if start is not None:
        a = int(start * sr)
        b = int(end * sr) if end is not None else len(sig)
        sig = sig[a:b]
        print(f"a analisar {start}-{end if end else len(sig)//sr+start} s")

    m = np.load("dfa_model.npz", allow_pickle=True)
    mk = np.load("masks.npz", allow_pickle=True)
    masks = {c: mk[f"poly_{c}"] for c in ["vespa", "abelha", "inverno", "verao"]}

    df_x, df_y, idx = ccp_scores(sig, sr, m["new_dfa"], m["new_dfa2"])
    labels = classify(df_x, df_y, masks)

    n_vespa = int(np.sum(labels == "vespa"))
    print(f"\nsegundos analisados: {len(labels)}")
    for c in ["vespa", "abelha", "inverno", "verao", "nenhuma"]:
        print(f"  {c:8s}: {int(np.sum(labels == c)):4d} s")
    print(f"\n>>> VESPA ASIÁTICA {'DETETADA' if n_vespa else 'NÃO detetada'} "
          f"({n_vespa} s classificados como vespa)")

    if plot:
        plot_1(df_x, df_y, labels, masks, m)
    return df_x, df_y, labels


def plot_1(df_x, df_y, labels, masks, m):
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = {"vespa": "red", "abelha": "blue",
              "inverno": "black", "verao": "cyan"}
    for c, poly in masks.items():
        p = np.vstack([poly, poly[0]])
        ax.plot(p[:, 0], p[:, 1], color=colors[c], lw=1, alpha=0.6)
    cmap = {"vespa": "red", "abelha": "blue", "inverno": "gray",
            "verao": "cyan", "nenhuma": "lightgray"}
    for c in cmap:
        sel = labels == c
        if sel.any():
            ax.scatter(df_x[sel], df_y[sel], marker="*", s=90,
                       color=cmap[c], edgecolor="k", linewidth=0.3,
                       label=f"teste: {c}")
    ax.set_xlabel("DF score 1"); ax.set_ylabel("DF score 2")
    ax.set_title("Deteção: pontos de teste projetados nas máscaras")
    ax.legend(); ax.grid(True)
    fig.tight_layout(); fig.savefig("fig_deteccao.png", dpi=130)
    print("figura guardada em fig_deteccao.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--start", type=float, default=None)
    ap.add_argument("--end", type=float, default=None)
    args = ap.parse_args()
    run(args.wav, args.start, args.end)
