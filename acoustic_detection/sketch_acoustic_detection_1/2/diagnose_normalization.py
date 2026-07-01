"""
diagnose_normalization.py

Investiga a anomalia A: normalização inconsistente entre treino (build_data.py)
e deteção (detect.py).

Não altera nenhum modelo. Só lê e compara.

Executa a partir de src/:
    python diagnose_normalization.py
"""

import numpy as np
import sys
import os

# garante que importamos os módulos locais
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from two_dft import two_dft, tdft_extract, CROP, SR, MF, TR


# ---------------------------------------------------------------------------
# Dois sinais de teste (sintéticos, sem dados reais necessários)
# ---------------------------------------------------------------------------

def make_signal_hornet():
    """Sinal sintético que imita vespa: frequência fundamental com modulação lenta."""
    t = np.arange(0, 1, 1 / SR)
    signal = np.sin(2 * np.pi * 150 * (t + 0.03 * np.sin(2 * np.pi * 4 * t)))
    return signal


def make_signal_bee():
    """Sinal sintético que imita abelha: 230 Hz com modulação mais rápida."""
    t = np.arange(0, 1, 1 / SR)
    signal = np.sin(2 * np.pi * 230 * (t + 0.02 * np.sin(2 * np.pi * 12 * t)))
    return signal


# ---------------------------------------------------------------------------
# Normalização modo TREINO  (build_data.py, linha 113-114)
#   denominador = max da coluna DC da 2DFT COMPLETA (antes do corte)
# ---------------------------------------------------------------------------

def normalize_train(signal):
    cropped, dc_column_full, _ = tdft_extract(signal, sr=SR, mf=MF, tr=TR)

    denominator = dc_column_full.max()           # <-- DC da 2DFT completa
    #denominator = cropped[:, 0].max()   # cortada
    normalized = cropped / denominator
    
    vector = normalized.flatten(order="F")
    return vector, denominator, dc_column_full


# ---------------------------------------------------------------------------
# Normalização modo DETEÇÃO  (detect.py — após correção Opção 1)
#   denominador = max da coluna DC da 2DFT COMPLETA (igual ao treino)
# ---------------------------------------------------------------------------

def normalize_detect(signal):
    _, two_d_transform, _ = two_dft(signal, MF, TR, SR)
    cropped = np.abs(two_d_transform[CROP, :])
    #denominator = cropped[:, 0].max()  # cortada
    denominator = np.abs(two_d_transform[:, 0]).max()   # DC da 2DFT COMPLETA
    normalized = cropped / denominator
    vector = normalized.flatten(order="F")
    return vector, denominator, two_d_transform[:, 0]


# ---------------------------------------------------------------------------
# Diagnóstico principal
# ---------------------------------------------------------------------------

def diagnose_signal(name, signal):
    print(f"\n{'='*60}")
    print(f"  Sinal: {name}")
    print(f"{'='*60}")

    vec_train, denom_train, dc_full = normalize_train(signal)
    vec_detect, denom_detect, _ = normalize_detect(signal)

    # denominadores
    dc_cropped_col = np.abs(two_dft(signal, MF, TR, SR)[1][CROP, 0])
    denom_train_check = dc_full.max()
    denom_detect_check = dc_cropped_col.max()

    print(f"\n  Denominador (treino)  = max(DC da 2DFT COMPLETA)  = {denom_train:.6f}")
    print(f"  Denominador (deteção) = max(DC da 2DFT CORTADA)   = {denom_detect:.6f}")
    print(f"  Rácio (treino/deteção)                             = {denom_train / denom_detect:.6f}")

    # são iguais?
    denominators_equal = np.isclose(denom_train, denom_detect)
    print(f"\n  Denominadores iguais? {denominators_equal}")

    # diferença entre os vetores
    diff = vec_train - vec_detect
    max_diff = np.abs(diff).max()
    mean_diff = np.abs(diff).mean()
    vectors_equal = np.allclose(vec_train, vec_detect)

    print(f"\n  Vetores (feature vectors) iguais? {vectors_equal}")
    print(f"  Diferença máx entre vetores:  {max_diff:.6f}")
    print(f"  Diferença média entre vetores: {mean_diff:.6f}")

    # quantas features diferem acima de tolerância mínima
    n_differ = int(np.sum(np.abs(diff) > 1e-10))
    print(f"  Nº de features com diferença > 1e-10: {n_differ} / {len(diff)}")

    # qual linha da 2DFT completa tem o valor máximo na coluna DC
    # (para perceber se o corte exclui essa linha ou não)
    dc_full_abs = np.abs(dc_full)
    max_row_full = int(np.argmax(dc_full_abs))
    freq_of_max = max_row_full * (SR / 2) / (dc_full_abs.size - 1)
    crop_start = CROP.start  # 3
    crop_stop = CROP.stop    # 60

    in_crop = crop_start <= max_row_full < crop_stop
    print(f"\n  Linha com max DC (2DFT completa): linha {max_row_full} "
          f"~= {freq_of_max:.0f} Hz")
    print(f"  Essa linha esta dentro do corte [{crop_start}:{crop_stop}]? {in_crop}")

    if not in_crop:
        print("  *** CONFIRMADO: o máximo está FORA do corte.")
        print("      Treino usa um denominador diferente do da deteção.")
    else:
        print("  O máximo está dentro do corte — neste sinal os dois modos "
              "usariam o mesmo denominador.")

    return {
        "denom_train": denom_train,
        "denom_detect": denom_detect,
        "max_diff": max_diff,
        "mean_diff": mean_diff,
        "max_row_full": max_row_full,
        "freq_of_max_hz": freq_of_max,
        "in_crop": in_crop,
    }


def run():
    print("\nDIAGNÓSTICO — Anomalia A: Normalização treino vs. deteção")
    print("(Nenhum modelo é alterado. Apenas análise.)")

    results = {}
    for name, signal in [("vespa sintética", make_signal_hornet()),
                          ("abelha sintética", make_signal_bee())]:
        results[name] = diagnose_signal(name, signal)

    # -----------------------------------------------------------------------
    # Resumo e proposta de correção
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print("  RESUMO")
    print(f"{'='*60}")
    for name, r in results.items():
        ratio = r["denom_train"] / r["denom_detect"]
        print(f"\n  [{name}]")
        print(f"    denom treino  = {r['denom_train']:.6f}")
        print(f"    denom deteção = {r['denom_detect']:.6f}")
        print(f"    rácio         = {ratio:.6f}  (≠1 → vetores escalonados diferentemente)")
        print(f"    max DC na linha {r['max_row_full']} ~= {r['freq_of_max_hz']:.0f} Hz  "
              f"| dentro do corte: {r['in_crop']}")

    

if __name__ == "__main__":
    run()
