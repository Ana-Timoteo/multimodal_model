"""
pca_dfa.py
==========
PCA + DFA (LDA do scikit-learn), com a lógica separada em funções:
    pca(...)  -> eixos PC + scores
    dfa(...)  -> direções discriminantes (via LDA)
O run(): carrega, chama pca/dfa, monta as imagens e grava.

Fluxo:
  1) PCA da base de treino (TDB) -> componentes principais (Eigenspectra) e
     scores (projeções de cada extrato nos PCs).
  2) DFA = Discriminant Function Analysis sobre os primeiros 9 PCs.
     DFA é, na prática, uma LDA (Linear Discriminant Analysis): procura as
     direções que MELHOR separam as 4 classes. A rotina `dfa` original (de
     R. Goodacre) não é pública; reconstruo-a com o problema de valores
     próprios clássico Sw^-1 Sb (entre-classes / dentro-das-classes).
  3) Reconstrói as 2 "imagens discriminantes" (discriminant 2DFTs) no espaço
     original de features e projeta cada extrato -> scores DF (A_x, A_y).

Lê:    results/data_tdb.npz
Grava: results/dfa_model.npz + results/fig_pca_dfa.png
"""




import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

#RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
#os.makedirs(RESULTS, exist_ok=True)
#MODELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
#os.makedirs(MODELS, exist_ok=True)
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(SRC_DIR)
RESULTS = os.path.join(MODULE_DIR, "results")
MODELS = os.path.join(MODULE_DIR, "models")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(MODELS, exist_ok=True)

# 7 tentativa
LIMIT = 9   # 9 nº de PCs usados pela DFA
N_DF = 2    # nº de funções discriminantes


# Análise de componentes principais (PCA) por SVD.
# Devolve os eixos principais (n_features x k) e os scores (n_amostras x k).
# PCA reduz:
# 2793 features → 7 PCs
def pca(training_database):
    centered = training_database - training_database.mean(0)
    # SVD
    # U  -> relação das amostras com os componentes
    # S  -> importância/força de cada componente
    # Vt -> direções dos componentes principais no espaço original das features
    u, s, vt = np.linalg.svd(centered, full_matrices=False)
    pc_axes = vt.T # eixos principais 
    scores = u * s # os extratos projetados nesses eixos

    # ADD to test
    # teste de variância explicada e desvio acumulado
    # explained_variance = s ** 2
    # explained_variance_ratio = explained_variance / explained_variance.sum()
    # cumulative_variance = np.cumsum(explained_variance_ratio)

    # deviation_ratio = s / s.sum()
    # cumulative_deviation = np.cumsum(deviation_ratio)

    # print("Variância acumulada nos 9 PCs:", cumulative_variance[8])
    # print("Desvio acumulado nos 9 PCs:", cumulative_deviation[8])

    # deviation_ratio = s / s.sum()
    # cumulative_deviation = np.cumsum(deviation_ratio)

    # target = 0.31
    # best_limit = np.argmin(np.abs(cumulative_deviation - target)) + 1

    # print("Melhor número de PCs para 31% dos desvios:", best_limit)
    # print("Desvio acumulado:", cumulative_deviation[best_limit - 1])

    # for index in range(15):
    #     print(index + 1, cumulative_deviation[index])

    return pc_axes, scores



# Devolve W (limit x n_df): as direções discriminantes no espaço dos PCs.
# descobre padrões principais nas 2DFTs
# e depois descobre como combinar esses padrões para separar as classes
def dfa(scores, labels, limit=LIMIT, n_df=N_DF):
    #  procura direções que separam melhor as classes
    lda = LinearDiscriminantAnalysis(n_components=n_df, solver="eigen") 
    # 
    lda.fit(scores[:, :limit], labels) #  usa apenas os primeiros PCs

    discriminant_directions = lda.scalings_[:, :n_df] # 2 direções discriminantes no espaço dos PCs
    return discriminant_directions


# Orquestra o pipeline: PCA, DFA, imagens discriminantes e scores DF.
# Devolve os scores DF (A_x, A_y), as duas imagens discriminantes e os tamanhos.
def run():
    data = np.load(os.path.join(MODELS, "data_tdb.npz"), allow_pickle=True)
    training_database = data["TDB"]
    data_sizes = data["sizes"] # data_sizes = [88, 112, 81, 20]
    shape_2d = tuple(int(value) for value in data["shape2d"]) #v

    # rótulo de classe por extrato (0=vespa, 1=abelha, 2=inverno, 3=verao)
    labels = []
    for class_index in range(len(data_sizes)):
        count = data_sizes[class_index]
        for _ in range(count):
            labels.append(class_index)
    labels = np.array(labels)
    # [0, 0, 0, ..., 0, 1, 1, 1, ..., 1, 2, 2, ..., 2, 3, 3, ..., 3]

    # scores - quanto cada extrato tem de cada PC, scores[:, :7]
    # W -> direções discriminantes no espaço dos PCs
    pc_axes, scores = pca(training_database)
    W = dfa(scores, labels)

    # imagens discriminantes no espaço de features, dois filtros
    # DF -> vector(2793,) -> 2DFT image (57,49)
    spectrum_1 = pc_axes[:, :LIMIT] @ W[:, 0] # DF score 1 
    spectrum_2 = pc_axes[:, :LIMIT] @ W[:, 1] # DF score 2
    new_dfa = spectrum_1.reshape(shape_2d, order="F") # imagem discriminante 1 (57 x n_rep)
    new_dfa2 = spectrum_2.reshape(shape_2d, order="F") # imagem discriminante 2 (57 x n_rep)

    # change
    # score DF de cada extrato = produto interno com cada imagem discriminante
    # a_x = training_database @ spectrum_1
    # a_y = training_database @ spectrum_2

    # ADD 
    mean_vector = training_database.mean(0)
    centered_database = training_database - mean_vector

    a_x = centered_database @ spectrum_1
    a_y = centered_database @ spectrum_2

    np.savez(os.path.join(MODELS, "dfa_model.npz"),
             new_dfa=new_dfa, new_dfa2=new_dfa2, 
             dfa_spec1=spectrum_1, dfa_spec2=spectrum_2, 
             A_x=a_x, A_y=a_y, data_sizes=data_sizes, shape2d=np.array(shape_2d), 
             mean_vector=mean_vector)
    print("modelo guardado em models/dfa_model.npz")

    plot_results(a_x, a_y, data_sizes, new_dfa, new_dfa2) # #  coordenadas DF1 e DF2 dos extratos
    return a_x, a_y, new_dfa, new_dfa2, data_sizes


# Desenha o scatterplot das 4 classes e as duas imagens discriminantes.
def plot_results(a_x, a_y, sizes, image_1, image_2):
    cuts = np.cumsum([0] + list(sizes)) # saber onde começa e acaba cada classe no a_x, a_y
    colors = ["red", "blue", "black", "cyan"]
    names = ["asian_hornet", "bee", "mid_winter", "mid_summer"]

    figure = plt.figure(figsize=(14, 6))

    scatter_axis = figure.add_subplot(1, 2, 1)
    for index in range(len(sizes)):
        start = cuts[index]
        end = cuts[index + 1]
        scatter_axis.scatter(
                            a_x[start:end],
                            a_y[start:end],
                            c=colors[index],
                            label=names[index])
        
    scatter_axis.set(xlabel="DF score 1", 
                     ylabel="DF score 2",
                     title="Result DFA")
    scatter_axis.legend()
    scatter_axis.grid(True)
 
    images = [(image_1, "DF spectrum 1"), (image_2, "DF spectrum 2")]

    for index in range(2):
        image, title = images[index]
        image_axis = figure.add_subplot(2, 2, 2 * (index + 1))
        image_axis.imshow(
                    np.abs(image),
                    aspect="auto",
                    extent=[0, 49, 1500, 0], 
                    cmap="jet")
        
        image_axis.set(
                    title=title, 
                    xlabel="Repetição espectral (Hz)",
                    ylabel="Frequência (Hz)")

    figure.tight_layout()
    out_path = os.path.join(RESULTS, "fig_pca_dfa.png")
    figure.savefig(out_path, dpi=130)
    print("figura guardada em results/fig_pca_dfa.png")

    plt.close(figure)


if __name__ == "__main__":
    run()
