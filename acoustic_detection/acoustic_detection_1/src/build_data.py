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

#MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
#os.makedirs(MODELS, exist_ok=True)
SRC_DIR = os.path.dirname(os.path.abspath(__file__))            # .../src
MODULE_DIR = os.path.dirname(SRC_DIR)                           # .../acoustic_detection_1
PROJECT_ROOT = os.path.dirname(os.path.dirname(MODULE_DIR))     # .../multimodal_model
DATA_AUDIO = os.path.join(PROJECT_ROOT, "data", "audio")
MODELS = os.path.join(MODULE_DIR, "models")
os.makedirs(MODELS, exist_ok=True)

WINDOW = 0.5   # +/- 0.5 s em torno de cada marca -> extrato de 1 s
# marca 21.0s -> extrato 20.5..21.5 s

# caminhos dos ficheiros (edita aqui)
FILES = {
    "A": "15-12-22 B_with_sound_02.wav", # 4
    "B": "15-12-22_with_sound_02.wav", # 3
    "C": "13-10-22 shotgun.wav", # 1
    "D": "13-10-22 shotgun 2.wav", # 2
    "E": "16-05-23.wav", #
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

# que conjuntos formam cada classe (a ordem define a ordem na TDB)
CLASSES = {
    "asian_hornet":   ["IHND", "IHD", "RHD1", "RHD2"],
    "bee":  ["BH", "BEE", "BEE16"],
    "winter": ["BGB", "BGC"],
    "summer":   ["BGE"],
}


# Lê o 1º canal de um ficheiro wav.
# Devolve o sinal (float) e a frequência de amostragem.
def load_audio(path):
    data, sr = sf.read(path, always_2d=True)
    signal = data[:, 0].astype(np.float64)
    return signal, sr


# Para cada marca de tempo: recorta 1 s, calcula a 2DFT cortada e normaliza
# pela amplitude (max da coluna 0 Hz da 2DFT completa)
# Devolve a lista de vetores 
def extract(signal, sr, marks):
    half = int(round(WINDOW * sr))
    vectors = []

    for mark in marks:
        center = int(round(mark * sr))
        low = center - half
        high = center + half

        if low < 0 or high > len(signal):
            print(f"  ! marca {mark}s fora dos limites — ignorada")
            continue

        cropped, dc_column, _ = tdft_extract(signal[low:high], sr=sr, mf=MF, tr=TR)
        # cropped from 75..1475 Hz Matriz(n_freq, n_rep)
        # dc_column from 0..24000 Hz 
        amplitude = dc_column.max() # completa
        #amplitude = cropped[:, 0].max() # cortada 75hz-1475hz
        normalized = cropped / amplitude # valores ficam relativos à amplitude máxima
        # 2D -> 1D 
        vector = normalized.flatten(order="F")   # 1 extrato de áudio → vetor com 2793 features
        vectors.append(vector)
    return vectors


# Constrói a base de treino completa a partir dos ficheiros em FILES.
# Devolve a matriz TDB, os tamanhos por classe e a forma 2D dos extratos.
def build():
    # 1) carregar cada ficheiro uma única vez
    audio = {}
    for letter in FILES:
        path = os.path.join(DATA_AUDIO, FILES[letter])
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Não encontrei {path}. Corrige FILES['{letter}'].")
        signal, sr = load_audio(path)
        audio[letter] = (signal, sr)
        print(f"  carregado {letter}: {path} ({len(signal) / sr:.1f} s)")

    # 2) extrair os vetores de cada conjunto de marcas
    groups = {}
    for group_name in TIMINGS:
        file_path, marks = TIMINGS[group_name] # maks = lista de tempos (s) para cada grupo
        signal, sr = audio[file_path] # carrega o ficheiro de áudio correspondente
        groups[group_name] = extract(signal, sr, marks) # groups[group_name] IHD,RHD1,RHD2,BH,...
        # lista com os vetores de cada marca de tempo (extratos de 1s) para cada grupo

        print(f"  {group_name:6s}: {len(groups[group_name]):3d} extratos")

    # 3) juntar os conjuntos por classe e empilhar na ordem certa
    class_blocks = []
    sizes = {}
    shape_2d = None
    for class_name in CLASSES:
        group_names = CLASSES[class_name] # lista de grupos que formam a classe
        #print('group_names:', group_names)

        class_vectors = [] # vetores de vários grupos juntos, todos pertencentes à mesma classe
        for group_name in group_names:
            for vector in groups[group_name]:
                class_vectors.append(vector)

        class_blocks.append(np.array(class_vectors)) # (n_vectors, n_features) Matriz com todos os vetores de uma classe
        # class_vectors = 88 vetore e cada vetor = 2793 features 
        # 1 matriz por classe
        sizes[class_name] = len(class_vectors) # para saber onde começa e acaba cada classe na TDB final

    # TDB (n_vectors, n_features) = (88+112+81+20, 2793) = (301, 2793)
    # cada linha  → um extrato de áudio, cada coluna → uma feature da 2DFT
    training_database = np.vstack(class_blocks) # impilha todas as matrizes de cada classe numa única matriz (TDB)

    # Shape 2D (57 x n_rep) para reconstruir imagens mais tarde
    first_group = list(groups.values())[0]
    first_vector = first_group[0]
    n_rep = first_vector.size // 57
    shape_2d = (57, n_rep) # 1D to 2D , can be (57,49), n_rep can change

    print(f"\n  TDB = {training_database.shape[0]} extratos x "
          f"{training_database.shape[1]} features")
    print(f"  tamanhos: {sizes}")

    out_path = os.path.join(MODELS, "data_tdb.npz")
    np.savez(out_path,
             TDB=training_database,
             sizes=np.array(list(sizes.values())),
             names=np.array(list(sizes.keys())),
             shape2d=np.array(shape_2d))
    print(f"  -> guardado em {out_path}")
    return training_database, sizes, shape_2d


if __name__ == "__main__":
    build()
