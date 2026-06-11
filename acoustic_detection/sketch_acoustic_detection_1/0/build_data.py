"""
build_data.py
============
Tradução de `read_sound_files.m` + `TDB.m`.

Constrói a BASE DE TREINO (Training Database, TDB) a partir das TUAS gravações
reais. As marcas de tempo (em segundos) são EXATAMENTE as que a autora anotou
no TDB.m — por isso reproduzes a base de dados real do paper, sem dados fictícios.

Mapeamento ficheiro -> letra (do read_sound_files.m / TDB.m):
    A = "15-12-22 B_with_sound_02.wav"   (usar 1º 22:00)
    B = "15-12-22_with_sound_02.wav"     (usar 1º 08:00)
    C = "13-10-22 shotgun.wav"           (usar 1º 03:33)
    D = "13-10-22 shotgun 2.wav"         (usar 1º 01:50)
    E = "16-05-23.wav"                   (usar 1º 05:20)

Edita o dicionário FILES em baixo com os caminhos para os teus ficheiros
(descarregados do Figshare; ver README).

Classes finais (ordem usada no PCA_DFA.m e no masking.m):
    vespa  (88)  = IHND + IHD + RHD1 + RHD2
    abelha (112) = BH + BEE + BEE16
    fundo_inverno (81) = BGB + BGC
    fundo_verao   (20) = BGE
"""

import os
import numpy as np
import soundfile as sf

# from coimbra_exemplo.two_dft import tdft_extract, SR, MF, TR
from two_dft import tdft_extract, SR, MF, TR

# --------------------------------------------------------------------------
# 1) CAMINHOS DOS TEUS FICHEIROS  (edita aqui!)
# --------------------------------------------------------------------------
FILES = {
    "A": "audio/15-12-22 B_with_sound_02.wav",
    "B": "audio/15-12-22_with_sound_02.wav",
    "C": "audio/13-10-22 shotgun.wav",
    "D": "audio/13-10-22 shotgun 2.wav",
    "E": "audio/16-05-23.wav",
}

WINDOW_LENGTH = 0.5     # +/- 0.5 s em torno de cada marca -> extrato de 1 s

# --------------------------------------------------------------------------
# 2) MARCAS DE TEMPO (em segundos) — cópia exata do TDB.m
#    (os intervalos MATLAB tipo 130:133 já vêm expandidos)
# --------------------------------------------------------------------------
TIMINGS = {
    # vespa irregular, não detetada / detetada (ficheiro A)
    "IHND": [21, 67, 75, 81, 91, 171, 179, 208, 221, 232, 239, 248, 253,
             506, 520, 523, 532, 539, 555, 563, 882],
    "IHD":  [15, 37, 63, 85, 197, 204, 217, 225, 263, 269, 442, 510, 515,
             526, 536, 1254, 1279.5],
    # vespa regular (ficheiros C e D)
    "RHD1": [3, 4, 5, 9, 10, 17, 18, 40, 41, 62, 68, 70, 72, 79, 85, 91, 98,
             107.5, 112, 118, 120, 155, 163, 166, 172, 185, 199],
    "RHD2": [3, 4, 5, 6, 7, 10, 11, 13, 14, 15, 22, 39, 41, 46, 47, 59, 60,
             61, 64, 70, 85, 92, 102],
    # abelhas (B, A, E)
    "BH":   [83, 91, 93, 98, 114, 123, 124, 128, 131, 141, 174, 208, 211,
             216, 237, 265.5, 319, 323, 338, 341.5, 350, 353, 355, 360, 361,
             362, 380, 391, 400, 401, 414, 417],
    "BEE":  [136, 148, 157, 167, 307.5, 309, 310, 312, 329, 357.5, 366, 368,
             373, 385, 388, 395, 427, 477, 493, 500, 579, 590, 631, 634, 638,
             667],
    "BEE16": [8.5, 12.7, 19, 20.7, 31, 39.5, 42, 46, 49.5, 52, 57, 61, 65,
              67.5, 71.5, 75, 80.5, 82.5, 84.5, 91, 93, 96, 98, 100.5, 106,
              119.5, 123, 130, 131, 132, 133, 134.5, 135.5, 141, 146, 149,
              153, 154, 155.5, 168, 171.5, 174.4, 182, 185, 193, 200.5, 203,
              211, 215.5, 229, 238, 242, 251.5, 254],
    # fundo de inverno (B, C)
    "BGB":  ([52, 53] + [61, 62, 63] + [101, 102, 109, 117, 147, 150, 162]
             + list(range(218, 234)) + list(range(243, 257))
             + list(range(274, 279)) + list(range(410, 413))
             + list(range(433, 437)) + list(range(450, 457))
             + list(range(459, 464))),
    "BGC":  (list(range(35, 38)) + list(range(44, 52)) + [142, 143, 202, 203]),
    
    # fundo de verão (E)
    "BGE":  [6, 25.5, 33, 35.5, 37, 43.5, 47, 74, 78.7, 96.7, 99, 102, 104,
             237, 266, 279, 282, 288.5, 305.5, 310],
}

# de que ficheiro vem cada conjunto de marcas
SOURCE = {"IHND": "A", "IHD": "A", "RHD1": "C", "RHD2": "D",
          "BH": "B", "BEE": "A", "BEE16": "E",
          "BGB": "B", "BGC": "C", "BGE": "E"}


# --------------------------------------------------------------------------
# 3) Carregar áudio e extrair as 2DFTs
# --------------------------------------------------------------------------
def load_audio(path):
    """Lê o canal 1 de um wav e devolve (sinal float, sr)."""
    data, sr = sf.read(path, always_2d=True)
    return data[:, 0].astype(np.float64), sr


def extract_group(signal, sr, marks):
    """Para cada marca, recorta 1 s, calcula a 2DFT cortada e normaliza
    pela amplitude (max da coluna de repetição 0 Hz da 2DFT completa).
    Fiel ao TDB.m. Devolve lista de 2DFTs cortadas e normalizadas."""
    out = []
    half = int(round(WINDOW_LENGTH * sr))
    for t in marks:
        c = int(round(t * sr))
        lo, hi = c - half, c + half
        if lo < 0 or hi > len(signal):
            print(f"  ! marca {t}s fora dos limites do ficheiro — ignorada")
            continue
        crop, full_dc, _ = tdft_extract(signal[lo:hi], sr=sr, mf=MF, tr=TR)
        mag = full_dc.max()                 # = max(tdft(:,1)) no MATLAB
        out.append(crop / mag)
    return out


def build():
    """Constrói a TDB completa. Devolve dicionário com os arrays empilhados
    e os tamanhos de cada classe."""
    # carregar os 5 ficheiros uma única vez
    audio = {}
    for letter, path in FILES.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Não encontrei {path}. Edita FILES em build_data.py com o "
                f"caminho real do ficheiro {letter}.")
        sig, sr = load_audio(path)
        if sr != SR:
            print(f"  aviso: {path} está a {sr} Hz (esperado {SR}).")
        audio[letter] = (sig, sr)
        print(f"  carregado {letter}: {path}  ({len(sig)/sr:.1f} s)")

    extracts = {}
    for name, marks in TIMINGS.items():
        sig, sr = audio[SOURCE[name]]
        extracts[name] = extract_group(sig, sr, marks)
        print(f"  {name:6s}: {len(extracts[name]):3d} extratos")

    def stack(names):
        arrs = [a for n in names for a in extracts[n]]
        # achatar cada 2DFT em coluna (ordem 'F' = column-major, como no MATLAB)
        return np.array([a.flatten(order="F") for a in arrs]), arrs

    vespa_vec, vespa_img = stack(["IHND", "IHD", "RHD1", "RHD2"])
    abelha_vec, _ = stack(["BH", "BEE", "BEE16"])
    inverno_vec, _ = stack(["BGB", "BGC"])
    verao_vec, _ = stack(["BGE"])

    TDB = np.vstack([vespa_vec, abelha_vec, inverno_vec, verao_vec])
    
    sizes = {"vespa": len(vespa_vec), "abelha": len(abelha_vec),
             "inverno": len(inverno_vec), "verao": len(verao_vec)}
    shape2d = vespa_img[0].shape   # (57, n_rep) para reconstruir imagens
    print(f"\n  TDB = {TDB.shape[0]} extratos x {TDB.shape[1]} features")
    print(f"  tamanhos: {sizes}")
    np.savez("data_tdb.npz", TDB=TDB, sizes=np.array(list(sizes.values())),
             names=np.array(list(sizes.keys())), shape2d=np.array(shape2d))
    print("  -> guardado em data_tdb.npz")
    return TDB, sizes, shape2d


if __name__ == "__main__":
    build()
