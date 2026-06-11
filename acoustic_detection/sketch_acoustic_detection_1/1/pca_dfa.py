"""
pca_dfa.py
==========
PCA + DFA (LDA do scikit-learn):
    pca(TDB)            -> eixos PC + scores
    dfa(scores, labels) -> direções discriminantes W (via LDA)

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

Lê:    resultados/data_tdb.npz
Grava: resultados/dfa_model.npz + resultados/fig_pca_dfa.png
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resultados")
os.makedirs(RESULTS, exist_ok=True)

LIMIT = 9   # PCs usados pela DFA
N_DF = 2    # funções discriminantes


"""PCA por SVD. 
Devolve:
 (eixos PC: n_features x k, scores: n_amostras x k)."""
def pca(TDB):
    
    Xc = TDB - TDB.mean(0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    pc_axes = Vt.T
    scores = U * S
    output = pc_axes, scores
    return output

"""
DFA = LDA sobre os primeiros `limit` PCs.

Parâmetros
    scores : (n_amostras x p)  -- primeiros p PCs
    labels : (n_amostras,)     -- inteiro de classe por amostra
    Devolve W : (p x n_df) -- direções discriminantes no espaço dos PCs.
"""
def dfa(scores, labels, limit=LIMIT, n_df=N_DF):
    lda = LinearDiscriminantAnalysis(n_components=n_df, solver="eigen")
    lda.fit(scores[:, :limit], labels)
    output = lda.scalings_[:, :n_df]
    return output


def run():
    data = np.load(os.path.join(RESULTS, "data_tdb.npz"), allow_pickle=True)
    TDB = data["TDB"]
    sizes = data["sizes"]  # [vespa, abelha, inverno, verao]
    shape2d = tuple(int(x) for x in data["shape2d"])

    # rótulos de classe por extrato (0=vespa,1=abelha,2=inverno,3=verao)
    labels = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)])

    # PCA + DFA
    pc_axes, scores = pca(TDB)
    W = dfa(scores, labels)

    # imagens discriminantes no espaço de features + scores DF de cada extrato
    dfa_spec1 = pc_axes[:, :LIMIT] @ W[:, 0]
    dfa_spec2 = pc_axes[:, :LIMIT] @ W[:, 1]
    new_dfa = dfa_spec1.reshape(shape2d, order="F")
    new_dfa2 = dfa_spec2.reshape(shape2d, order="F")

    # scores DF de cada extrato (produto interno = CCP) 
    A_x = TDB @ dfa_spec1
    A_y = TDB @ dfa_spec2


    np.savez(os.path.join(RESULTS, "dfa_model.npz"),
             new_dfa=new_dfa, new_dfa2=new_dfa2,
             dfa_spec1=dfa_spec1, dfa_spec2=dfa_spec2,
             A_x=A_x, A_y=A_y, sizes=sizes, shape2d=np.array(shape2d))
    print("modelo guardado em resultados/dfa_model.npz")

    graphic(A_x, A_y, sizes, new_dfa, new_dfa2)

    output = A_x, A_y, new_dfa, new_dfa2, sizes
    return output


def graphic(A_x, A_y, sizes, d1, d2):
    cuts = np.cumsum([0, *sizes])
    cores = ["red", "blue", "black", "cyan"]
    nomes = ["vespa", "abelha", "fundo inverno", "fundo verão"]

    fig = plt.figure(figsize=(14, 6))
    ax = fig.add_subplot(1, 2, 1)
    
    for i in range(4):
        ax.scatter(A_x[cuts[i]:cuts[i + 1]], A_y[cuts[i]:cuts[i + 1]],
                   c=cores[i], label=nomes[i])
    ax.set(xlabel="DF score 1", ylabel="DF score 2", title="Resultado DFA")
    ax.legend(); ax.grid(True)

    for k, (img, ttl) in enumerate([(d1, "DF spectrum 1"), (d2, "DF spectrum 2")]):
        a = fig.add_subplot(2, 2, 2 * (k + 1))
        a.imshow(np.abs(img), aspect="auto", extent=[0, 49, 1500, 0], cmap="jet")
        a.set(title=ttl, xlabel="Repetição espectral (Hz)", ylabel="Frequência (Hz)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig_pca_dfa.png"), dpi=130)
    print("figura guardada em resultados/fig_pca_dfa.png")


if __name__ == "__main__":
    run()
