"""
plot_thesis_figures.py

Gera as figuras do Capítulo 4 da tese usando as funções existentes do projecto.
  - Fig 4.1: imagens 2DFT de vespa e abelha (exemplos de treino)
  - Fig 4.2: scatter dos 301 segmentos de treino no espaço DF
  - Fig 4.3: imagens discriminantes DF1 e DF2
  - Fig 4.4: comparação de máscaras (convexo, alpha=7, alpha=9, auto)
  - Fig 4.5: resultado de deteção em 27-07-23

Grava: results/fig4_1.png  ...  results/fig4_5.png
"""

import os
import csv
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)

# Importa funções e constantes existentes — sem replicar lógica
from two_dft   import two_dft, tdft_extract, CROP, SR, MF, TR
from build_data import load_audio, DATA_AUDIO, TIMINGS, FILES, WINDOW
from masking   import class_clouds, convex_polygon, in_polygon

MODULE_DIR  = os.path.dirname(SRC_DIR)
MODELS_DIR  = os.path.join(MODULE_DIR, "models")
RESULTS_DIR = os.path.join(MODULE_DIR, "results")

CLASSES = ["asian_hornet", "bee", "winter", "summer"]
CLASS_COLORS = {
    "asian_hornet": "red",
    "bee":          "blue",
    "winter":       "black",
    "summer":       "cyan",
}
CLASS_LABELS_PT = {
    "asian_hornet": "Vespa asiática",
    "bee":          "Abelha melífera",
    "winter":       "Fundo inverno",
    "summer":       "Fundo verão",
}


# Carrega as máscaras de um ficheiro masks.npz específico.
def load_masks(masks_path):
    data = np.load(masks_path, allow_pickle=True)
    return {name: data[f"poly_{name}"] for name in CLASSES}


# Extrai um segmento de 1 s centrado em mark_s e devolve a 2DFT normalizada.
# Usa a mesma lógica de build_data.extract() mas devolve a imagem 2D
# em vez do vetor achatado, para poder plotar.
def extract_tdft_image(signal, sr, mark_s):
    half = int(round(WINDOW * sr))
    center = int(round(mark_s * sr))
    segment = signal[center - half : center + half]

    cropped, dc_column, axes = tdft_extract(segment, sr=sr, mf=MF, tr=TR)
    amplitude = dc_column.max()
    normalized = cropped / amplitude                # (57, 49) — igual ao build_data
    return normalized, axes


# ─────────────────────────────────────────────────────────────────────
# Figura 4.1 — Imagens 2DFT de vespa e abelha
# ─────────────────────────────────────────────────────────────────────
def plot_figure_4_1():
    # Ficheiro A: marca IHND[0]=21s (vespa) e BEE[0]=136s (abelha)
    wav_path = os.path.join(DATA_AUDIO, FILES["A"])
    signal, sr = load_audio(wav_path)                # usa build_data.load_audio

    mark_hornet = TIMINGS["IHND"][1][0]              # 21 s
    mark_bee    = TIMINGS["BEE"][1][0]               # 136 s

    img_hornet, axes = extract_tdft_image(signal, sr, mark_hornet)
    img_bee, _       = extract_tdft_image(signal, sr, mark_bee)

    # Eixos reais vindos de two_dft() — não hardcoded
    freq_axis = axes["freq_hz"][CROP]    # 75..1475 Hz
    rep_axis  = axes["rep_hz"]           # 0..50 Hz

    extent = [rep_axis[0], rep_axis[-1], freq_axis[0], freq_axis[-1]]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10, 4))

    for ax, img, title in [
        (ax_left,  img_hornet, "Vespa asiática"),
        (ax_right, img_bee,    "Abelha melífera"),
    ]:
        im = ax.imshow(img, aspect="auto", origin="lower",
                       extent=extent, cmap="hot")
        ax.set_xlabel("Taxa de repetição espetral (Hz)")
        ax.set_ylabel("Frequência acústica (Hz)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, label="Amplitude norm.")

    fig.suptitle("Figura 4.1 — Imagens 2DFT de treino")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig4_1.png")
    fig.savefig(out, dpi=150)
    print(f"Fig 4.1 saved: {out}")


# ─────────────────────────────────────────────────────────────────────
# Figura 4.2 — Scatter dos 301 segmentos no espaço DF
# ─────────────────────────────────────────────────────────────────────
def plot_figure_4_2():
    model  = np.load(os.path.join(MODELS_DIR, "dfa_model.npz"), allow_pickle=True)
    clouds = class_clouds(model["A_x"], model["A_y"], model["data_sizes"])  # masking.py

    fig, ax = plt.subplots(figsize=(7, 6))
    for name in CLASSES:
        x, y = clouds[name]
        ax.scatter(x, y, color=CLASS_COLORS[name], s=30, alpha=0.7,
                   label=f"{CLASS_LABELS_PT[name]} (n={len(x)})")

    ax.set_xlabel("DF1")
    ax.set_ylabel("DF2")
    ax.set_title("Figura 4.2 — Espaço discriminante: segmentos de treino")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig4_2.png")
    fig.savefig(out, dpi=150)
    print(f"Fig 4.2 saved: {out}")


# ─────────────────────────────────────────────────────────────────────
# Figura 4.3 — Imagens discriminantes (DF1 e DF2 como 2DFT)
# ─────────────────────────────────────────────────────────────────────
def plot_figure_4_3():
    model   = np.load(os.path.join(MODELS_DIR, "dfa_model.npz"), allow_pickle=True)
    df1_img = model["new_dfa"]     # (57, 49) — já na forma 2D
    df2_img = model["new_dfa2"]

    # Eixos reais calculados uma vez a partir de um sinal fictício
    dummy = np.zeros(SR)
    _, _, axes = two_dft(dummy)
    freq_axis = axes["freq_hz"][CROP]
    rep_axis  = axes["rep_hz"]
    extent    = [rep_axis[0], rep_axis[-1], freq_axis[0], freq_axis[-1]]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(10, 4))

    for ax, img, title in [
        (ax_left,  df1_img, "1.ª função discriminante (DF1)"),
        (ax_right, df2_img, "2.ª função discriminante (DF2)"),
    ]:
        vmax = np.abs(img).max()
        im = ax.imshow(img, aspect="auto", origin="lower", extent=extent,
                       cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        ax.set_xlabel("Taxa de repetição espetral (Hz)")
        ax.set_ylabel("Frequência acústica (Hz)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)

    fig.suptitle("Figura 4.3 — Imagens discriminantes")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig4_3.png")
    fig.savefig(out, dpi=150)
    print(f"Fig 4.3 saved: {out}")


# ─────────────────────────────────────────────────────────────────────
# Figura 4.4 — Comparação de máscaras
# ─────────────────────────────────────────────────────────────────────
def plot_figure_4_4():
    model  = np.load(os.path.join(MODELS_DIR, "dfa_model.npz"), allow_pickle=True)
    clouds = class_clouds(model["A_x"], model["A_y"], model["data_sizes"])  # masking.py

    # Casco convexo usando masking.convex_polygon() (não replicar)
    masks_convex = {}
    for name in CLASSES:
        x, y = clouds[name]
        points = np.column_stack([x, y])
        masks_convex[name] = convex_polygon(points)   # masking.convex_polygon

    masks_a7   = load_masks(os.path.join(MODELS_DIR, "alpha limite7", "masks.npz"))
    masks_a9   = load_masks(os.path.join(MODELS_DIR, "alpha milite9", "masks.npz"))
    masks_auto = load_masks(os.path.join(MODELS_DIR, "masks.npz"))

    panels = [
        ("Casco convexo",     masks_convex),
        ("Casco côncavo α=7", masks_a7),
        ("Casco côncavo α=9", masks_a9),
        ("α automático",      masks_auto),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5), sharey=True)

    for ax, (title, masks) in zip(axes, panels):
        for name in CLASSES:
            x, y = clouds[name]
            ax.scatter(x, y, color=CLASS_COLORS[name], s=8, alpha=0.3)
            poly = masks[name]
            closed = np.vstack([poly, poly[0]])
            ax.plot(closed[:, 0], closed[:, 1],
                    color=CLASS_COLORS[name], linewidth=1.8,
                    label=CLASS_LABELS_PT[name])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("DF1")
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("DF2")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4,
               fontsize=9, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Figura 4.4 — Comparação de máscaras de classe")
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig4_4.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Fig 4.4 saved: {out}")


# ─────────────────────────────────────────────────────────────────────
# Figura 4.5 — Resultado de deteção (27-07-23)
# ─────────────────────────────────────────────────────────────────────
def plot_figure_4_5():
    predictions_path = os.path.join(RESULTS_DIR, "predictions_27-07-23.csv")
    model  = np.load(os.path.join(MODELS_DIR, "dfa_model.npz"), allow_pickle=True)
    clouds = class_clouds(model["A_x"], model["A_y"], model["data_sizes"])
    masks  = load_masks(os.path.join(MODELS_DIR, "masks.npz"))

    times, df1_vals, df2_vals, pred_classes = [], [], [], []
    with open(predictions_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            times.append(float(row["time_s"]))
            df1_vals.append(float(row["df1"]))
            df2_vals.append(float(row["df2"]))
            pred_classes.append(row["predicted_class"])

    df1_vals    = np.array(df1_vals)
    df2_vals    = np.array(df2_vals)
    pred_classes = np.array(pred_classes)

    fig, ax = plt.subplots(figsize=(8, 7))

    # Nuvem de treino em fundo
    for name in CLASSES:
        x, y = clouds[name]
        ax.scatter(x, y, color=CLASS_COLORS[name], s=10, alpha=0.2)

    # Contorno das máscaras
    for name in CLASSES:
        poly = masks[name]
        closed = np.vstack([poly, poly[0]])
        ax.plot(closed[:, 0], closed[:, 1],
                color=CLASS_COLORS[name], linewidth=1.5, label=CLASS_LABELS_PT[name])

    # Pontos de teste coloridos por classe
    test_colors = dict(CLASS_COLORS)
    test_colors["other"] = "lightgray"
    for name in list(CLASSES) + ["other"]:
        sel = pred_classes == name
        if sel.any():
            marker = "*" if name == "asian_hornet" else "o"
            size   = 60  if name == "asian_hornet" else 20
            ax.scatter(df1_vals[sel], df2_vals[sel],
                       color=test_colors[name], marker=marker, s=size,
                       alpha=0.7, edgecolors="k", linewidths=0.3,
                       label=f"Teste: {CLASS_LABELS_PT.get(name, name)} ({sel.sum()})")

    ax.set_xlabel("DF1")
    ax.set_ylabel("DF2")
    ax.set_title("Figura 4.5 — Resultado de deteção: 27-07-23")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig4_5.png")
    fig.savefig(out, dpi=150)
    print(f"Fig 4.5 saved: {out}")


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print("Generating thesis figures...")
    plot_figure_4_1()
    plot_figure_4_2()
    plot_figure_4_3()
    plot_figure_4_4()
    plot_figure_4_5()
    print("Done.")