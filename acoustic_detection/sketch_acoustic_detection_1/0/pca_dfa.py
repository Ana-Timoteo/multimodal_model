"""
pca_dfa.py
==========
Tradução de `PCA_DFA.m`.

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

NOTA HONESTA: como a rotina `dfa` exata não é pública, os eixos DF que obténs
podem estar rodados/espelhados/reescalados face às figuras do paper. A
ESTRUTURA de separação (vespa bem destacada das outras) preserva-se, e como
as máscaras são reconstruídas a partir desta mesma projeção, a classificação
é internamente consistente.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIMIT = 9     # nº de PCs passados à DFA (igual ao 'limit = 9' do PCA_DFA.m)
N_DF = 2      # nº de funções discriminantes retidas


def pca(TDB):
    """PCA por SVD. Devolve scores (n_amostras x k) e eixos PC (n_features x k).
    Equivalente ao eig(Xc'Xc) do MATLAB, mas mais estável numericamente."""
    mean = TDB.mean(axis=0)
    Xc = TDB - mean
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig_spectra = Vt.T               # (n_features x k) eixos principais
    scores = U * S                   # (n_amostras x k) projeções
    return scores, eig_spectra, mean


def dfa(scores, labels, n_df=N_DF):
    """LDA clássica sobre os scores PCA (reconstrução da rotina `dfa`).

    Parâmetros
    ----------
    scores : (n_amostras x p)  -- primeiros p PCs
    labels : (n_amostras,)     -- inteiro de classe por amostra
    Devolve W : (p x n_df) -- direções discriminantes no espaço dos PCs.
    """
    classes = np.unique(labels)
    p = scores.shape[1]
    mean_all = scores.mean(axis=0)
    Sw = np.zeros((p, p))
    Sb = np.zeros((p, p))
    for c in classes:
        Xc = scores[labels == c]
        mc = Xc.mean(axis=0)
        Sw += (Xc - mc).T @ (Xc - mc)
        d = (mc - mean_all).reshape(-1, 1)
        Sb += Xc.shape[0] * (d @ d.T)
    # problema de valores próprios generalizado Sw^-1 Sb
    eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(Sw) @ Sb)
    eigvals = np.real(eigvals)
    eigvecs = np.real(eigvecs)
    order = np.argsort(eigvals)[::-1]        # maiores primeiro
    W = eigvecs[:, order[:n_df]]
    return W


def run(tdb_file="data_tdb.npz", make_plots=True):
    data = np.load(tdb_file, allow_pickle=True)
    TDB = data["TDB"]
    sizes = data["sizes"]            # [vespa, abelha, inverno, verao]
    shape2d = tuple(int(x) for x in data["shape2d"])

    # rótulos de classe por extrato (0=vespa,1=abelha,2=inverno,3=verao)
    labels = np.concatenate([np.full(n, i) for i, n in enumerate(sizes)])

    # ---- PCA ----
    scores, eig_spectra, mean = pca(TDB)
    scores9 = scores[:, :LIMIT]

    # ---- DFA (LDA) ----
    W = dfa(scores9, labels, N_DF)

    # ---- imagens discriminantes no espaço de features ----
    #   DFA_spectrum_k = soma_j W[j,k] * eixo_PC_j
    dfa_spec1 = eig_spectra[:, :LIMIT] @ W[:, 0]      # (n_features,)
    dfa_spec2 = eig_spectra[:, :LIMIT] @ W[:, 1]
    new_dfa = dfa_spec1.reshape(shape2d, order="F")   # imagem 57 x n_rep
    new_dfa2 = dfa_spec2.reshape(shape2d, order="F")

    # ---- scores DF de cada extrato (produto interno = CCP) ----
    A_x = TDB @ dfa_spec1
    A_y = TDB @ dfa_spec2

    np.savez("dfa_model.npz",
             new_dfa=new_dfa, new_dfa2=new_dfa2,
             dfa_spec1=dfa_spec1, dfa_spec2=dfa_spec2,
             A_x=A_x, A_y=A_y, sizes=sizes, shape2d=np.array(shape2d))
    print("modelo DFA guardado em dfa_model.npz")

    if make_plots:
        _plots(A_x, A_y, sizes, new_dfa, new_dfa2)
    return A_x, A_y, new_dfa, new_dfa2, sizes


def _plots(A_x, A_y, sizes, new_dfa, new_dfa2):
    nh, nb, ni, nv = sizes
    i0, i1, i2, i3 = 0, nh, nh + nb, nh + nb + ni
    fig = plt.figure(figsize=(14, 6))
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.scatter(A_x[i0:i1], A_y[i0:i1], c="red", label="vespa")
    ax1.scatter(A_x[i1:i2], A_y[i1:i2], c="blue", label="abelha")
    ax1.scatter(A_x[i2:i3], A_y[i2:i3], c="black", label="fundo inverno")
    ax1.scatter(A_x[i3:], A_y[i3:], c="cyan", label="fundo verão")
    ax1.set_xlabel("DF score 1"); ax1.set_ylabel("DF score 2")
    ax1.set_title("Resultado DFA (scatterplot)"); ax1.legend(); ax1.grid(True)

    ax2 = fig.add_subplot(2, 2, 2)
    ax2.imshow(np.abs(new_dfa), aspect="auto", origin="upper",
               extent=[0, 49, 1500, 0], cmap="jet")
    ax2.set_title("DF spectrum 1"); ax2.set_xlabel("Repetição espectral (Hz)")
    ax2.set_ylabel("Frequência (Hz)")
    ax3 = fig.add_subplot(2, 2, 4)
    ax3.imshow(np.abs(new_dfa2), aspect="auto", origin="upper",
               extent=[0, 49, 1500, 0], cmap="jet")
    ax3.set_title("DF spectrum 2"); ax3.set_xlabel("Repetição espectral (Hz)")
    ax3.set_ylabel("Frequência (Hz)")
    fig.tight_layout()
    fig.savefig("fig_pca_dfa.png", dpi=130)
    print("figura guardada em fig_pca_dfa.png")


if __name__ == "__main__":
    run()
