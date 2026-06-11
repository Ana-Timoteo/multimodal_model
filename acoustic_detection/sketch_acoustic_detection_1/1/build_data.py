"""
build_data.py

Constrói a base de treino (TDB) a partir das gravações.
Tradução de read_sound_files.m + TDB.m. As marcas de tempo são as anotações
originais da autora (TDB.m).

Classes (mesma ordem do PCA_DFA.m / masking.m):
    vespa  (88) = IHND+IHD+RHD1+RHD2 | abelha (112) = BH+BEE+BEE16
    inverno (81) = BGB+BGC           | verao  (20) = BGE

"""

import os
import numpy as np
import soundfile as sf
from two_dft import tdft_extract, SR, MF, TR

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
os.makedirs(RESULTS_DIR, exist_ok=True)

WINDOW = 0.5   # +/- 0.5 s em torno de cada marca -> extrato de 1 s

# caminhos dos ficheiros (edita aqui)
FILES = {
    "A": "audio/15-12-22 B_with_sound_02.wav",
    "B": "audio/15-12-22_with_sound_02.wav",
    "C": "audio/13-10-22 shotgun.wav",
    "D": "audio/13-10-22 shotgun 2.wav",
    "E": "audio/16-05-23.wav",
}

# marcas de tempo (s) por conjunto -> (ficheiro de origem, lista de tempos)
TIMINGS = {
    # vespa irregular, não detetada / detetada (ficheiro A)
    "IHND": ("A", [21, 67, 75, 81, 91, 171, 179, 208, 221, 232, 239, 248, 253,
                   506, 520, 523, 532, 539, 555, 563, 882]),
    "IHD":  ("A", [15, 37, 63, 85, 197, 204, 217, 225, 263, 269, 442, 510, 515,
                   526, 536, 1254, 1279.5]),
    # vespa regular (ficheiros C e D)
    "RHD1": ("C", [3, 4, 5, 9, 10, 17, 18, 40, 41, 62, 68, 70, 72, 79, 85, 91,
                   98, 107.5, 112, 118, 120, 155, 163, 166, 172, 185, 199]),
    "RHD2": ("D", [3, 4, 5, 6, 7, 10, 11, 13, 14, 15, 22, 39, 41, 46, 47, 59,
                   60, 61, 64, 70, 85, 92, 102]),
    # abelhas (B, A, E)
    "BH":   ("B", [83, 91, 93, 98, 114, 123, 124, 128, 131, 141, 174, 208, 211,
                   216, 237, 265.5, 319, 323, 338, 341.5, 350, 353, 355, 360,
                   361, 362, 380, 391, 400, 401, 414, 417]),
    "BEE":  ("A", [136, 148, 157, 167, 307.5, 309, 310, 312, 329, 357.5, 366,
                   368, 373, 385, 388, 395, 427, 477, 493, 500, 579, 590, 631,
                   634, 638, 667]),
    "BEE16": ("E", [8.5, 12.7, 19, 20.7, 31, 39.5, 42, 46, 49.5, 52, 57, 61, 65,
                    67.5, 71.5, 75, 80.5, 82.5, 84.5, 91, 93, 96, 98, 100.5,
                    106, 119.5, 123, 130, 131, 132, 133, 134.5, 135.5, 141, 146,
                    149, 153, 154, 155.5, 168, 171.5, 174.4, 182, 185, 193,
                    200.5, 203, 211, 215.5, 229, 238, 242, 251.5, 254]),
    # fundo de inverno (B, C)
    "BGB":  ("B", [52, 53, 61, 62, 63, 101, 102, 109, 117, 147, 150, 162]
                  + list(range(218, 234)) + list(range(243, 257))
                  + list(range(274, 279)) + list(range(410, 413))
                  + list(range(433, 437)) + list(range(450, 457))
                  + list(range(459, 464))),
    "BGC":  ("C", list(range(35, 38)) + list(range(44, 52)) + [142, 143, 202, 203]),
    # fundo de verão (E)
    "BGE":  ("E", [6, 25.5, 33, 35.5, 37, 43.5, 47, 74, 78.7, 96.7, 99, 102, 104,
                   237, 266, 279, 282, 288.5, 305.5, 310]),
}

# que conjuntos formam cada classe
CLASSES = {
    "vespa":   ["IHND", "IHD", "RHD1", "RHD2"],
    "abelha":  ["BH", "BEE", "BEE16"],
    "inverno": ["BGB", "BGC"],
    "verao":   ["BGE"],
}

# 3) Carregar áudio e extrair as 2DFTs
def load_audio(path):
    """Lê o 1º canal de um wav -> (sinal, sr)."""
    data, sr = sf.read(path, always_2d=True)
    return data[:, 0].astype(np.float64), sr


def extract(signal, sr, marks):
    """Para cada marca: recorta 1 s, calcula a 2DFT cortada e normaliza pela
    amplitude (max da coluna 0 Hz da 2DFT completa). Devolve lista de vetores."""
    half = int(round(WINDOW * sr))
    out = []
    for t in marks:
        c = int(round(t * sr))
        if c - half < 0 or c + half > len(signal):
            print(f"  ! marca {t}s fora dos limites — ignorada")
            continue
        crop, full_dc, _ = tdft_extract(signal[c - half:c + half], sr=sr, mf=MF, tr=TR)
        out.append((crop / full_dc.max()).flatten(order="F"))  # ordem 'F' = MATLAB
    return out


def build():
    # 1) carregar cada ficheiro uma vez
    audio = {}
    for letter, path in FILES.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Não encontrei {path}. Corrige FILES['{letter}'].")
        audio[letter] = load_audio(path)
        print(f"  carregado {letter}: {path} ({len(audio[letter][0]) / SR:.1f} s)")

    # 2) extrair os vetores de cada conjunto de marcas
    groups = {}
    for name, (src, marks) in TIMINGS.items():
        sig, sr = audio[src]
        groups[name] = extract(sig, sr, marks)
        print(f"  {name:6s}: {len(groups[name]):3d} extratos")

    # 3) juntar por classe e empilhar na ordem certa
    blocks, sizes = [], {}
    shape2d = None
    for cls, names in CLASSES.items():
        extracts = [v for n in names for v in groups[n]]
        blocks.append(np.array(extracts))
        sizes[cls] = len(extracts)
    TDB = np.vstack(blocks)

    # forma 2D (57 x n_rep) para reconstruir imagens mais tarde
    first = next(iter(groups.values()))[0]
    n_rep = first.size // 57
    shape2d = (57, n_rep) # (57, n_rep) para reconstruir imagens

    print(f"\n  TDB = {TDB.shape[0]} extratos x {TDB.shape[1]} features")
    print(f"  tamanhos: {sizes}")
    
    # Alteração: guardar a TDB e os tamanhos num ficheiro .npz para uso posterior
    out = os.path.join(RESULTS_DIR, "data_tdb.npz")
    np.savez(out, TDB=TDB, sizes=np.array(list(sizes.values())),
             names=np.array(list(sizes.keys())), shape2d=np.array(shape2d))
    print(f"  -> guardado em {out}")
    return TDB, sizes, shape2d


if __name__ == "__main__":
    build()
