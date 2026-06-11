"""
two_dft.py
===========
Tradução para Python da função MATLAB `two_D_FT_Gaussian`, que é o coração
de todo o método do paper de Hall et al. (2025).

A função original NÃO está no repositório público (vive numa pasta privada
`useful_matlab_function`). Esta é uma reconstrução FIEL, baseada em:
  - a descrição da Fig. 2 do paper (forma de onda -> espectrograma -> 2DFT);
  - as restrições dos eixos no código público:
        eixo x (repetição espectral): 0 .. 0.5*MF/tr  = 50 Hz
        eixo y (frequência):          0 .. S_R/2      = 24000 Hz
        corte vertical usado no TDB.m: linhas 4:60     ~ 75 .. 1475 Hz
  - o nome da função ("Gaussian") -> janela Gaussiana de curta duração.

O que é a 2DFT (Two-Dimensional Fourier Transform), em três passos:
  1) Parte-se 1 segundo de áudio em janelas curtas (tr = 0.04 s) e calcula-se
     o espetro de cada uma -> ESPECTROGRAMA (frequência x tempo).
  2) Para cada LINHA de frequência do espectrograma (uma série temporal que
     mostra como aquela frequência varia ao longo do tempo) calcula-se outra
     FFT -> isto mede a "taxa de repetição espectral" (quantas vezes por
     segundo o espetro se expande/contrai). É a assinatura do voo em
     suspensão ("hovering") da vespa.
  3) O resultado é uma imagem 2D: frequência (y) x repetição espectral (x).
"""

import numpy as np


def gausswin(N, alpha=2.5):
    """Réplica de `gausswin(N, alpha)` do MATLAB (alpha=2.5 por omissão)."""
    n = np.arange(N) - (N - 1) / 2.0
    return np.exp(-0.5 * (alpha * n / ((N - 1) / 2.0)) ** 2)


def two_dft(signal, MF=4, tr=0.04, sr=48000):
    """
    Calcula a 2DFT de um troço de áudio.

    Parâmetros
    ----------
    signal : array 1D
        Troço de áudio (idealmente ~1 segundo).
    MF : int
        "Multiplication factor" do paper = sobreamostragem temporal do
        espectrograma. O salto entre janelas é (tr / MF) segundos.
        Define o máximo do eixo de repetição espectral = 0.5*MF/tr Hz.
    tr : float
        "Temporal resolution" = duração de cada janela curta (0.04 s).
    sr : int
        Frequência de amostragem (48000 Hz no projeto).

    Devolve
    -------
    spec : ndarray (n_freq, n_frames)
        Espectrograma (magnitude).
    tdft : ndarray (n_freq, n_rep)
        A 2DFT (magnitude). Linhas = frequência (0..sr/2),
        colunas = repetição espectral (0..0.5*MF/tr).
    axes : dict
        Vetores de eixos em Hz, úteis para desenhar com extensão correta.
    """
    signal = np.asarray(signal, dtype=np.float64).ravel()

    win_len = int(round(tr * sr))          # 0.04 s  -> 1920 amostras
    hop = int(round(tr / MF * sr))         # 0.01 s  -> 480 amostras
    if hop < 1:
        hop = 1
    w = gausswin(win_len)

    # ---- Passo 1: espectrograma (espetros de curta duração empilhados) ----
    starts = range(0, len(signal) - win_len + 1, hop)
    cols = [np.abs(np.fft.rfft(signal[s:s + win_len] * w)) for s in starts]
    if len(cols) == 0:
        raise ValueError(
            f"Sinal demasiado curto ({len(signal)} amostras) para janela de "
            f"{win_len}. Garante troços de ~1 s a {sr} Hz."
        )
    spec = np.asarray(cols).T              # (n_freq, n_frames)

    # ---- Passo 2: FFT ao longo do tempo de cada linha de frequência -> 2DFT
    tdft = np.abs(np.fft.rfft(spec, axis=1))   # (n_freq, n_rep)

    # ---- Eixos (em Hz) ----
    n_freq = spec.shape[0]
    n_rep = tdft.shape[1]
    freq_axis = np.linspace(0, sr / 2.0, n_freq)          # 0..24000 Hz
    fs_rep = sr / hop                                      # 100 Hz
    rep_axis = np.linspace(0, fs_rep / 2.0, n_rep)         # 0..50 Hz
    axes = {"freq_hz": freq_axis, "rep_hz": rep_axis,
            "win_len": win_len, "hop": hop}
    return spec, tdft, axes


# Constantes do projeto (iguais ao TDB.m / CCP.m)
SR = 48000
MF = 4
TR = 0.04
CROP = slice(3, 60)   # MATLAB 4:60 (1-indexado) -> Python 3:60 (0-indexado)


def tdft_extract(signal, sr=SR, mf=MF, tr=TR):
    """2DFT de um troço, já cortada em frequência (linhas 4:60, ~75-1475 Hz).

    Devolve a 2DFT cortada (57 x n_rep) e a coluna 0 (repetição = 0 Hz)
    da 2DFT COMPLETA, que o TDB.m usa para normalizar pela amplitude.
    """
    spec, tdft, axes = two_dft(signal, MF=mf, tr=tr, sr=sr)
    full_dc_col = tdft[:, 0]          # coluna de repetição 0 Hz, gama completa
    return tdft[CROP, :], full_dc_col, axes


if __name__ == "__main__":
    # Auto-teste de SANIDADE (apenas dimensões/eixos; não são dados reais).
    t = np.arange(0, 1.0, 1 / SR)
    sig = np.sin(2 * np.pi * 110 * (t + 0.02 * np.sin(2 * np.pi * 4 * t)))
    crop, dc, axes = tdft_extract(sig)
    print("janela =", axes["win_len"], "salto =", axes["hop"])
    print("2DFT cortada:", crop.shape, "(esperado 57 x 49)")
    print("freq linha 0 =", round(axes["freq_hz"][CROP][0], 1), "Hz")
    print("freq linha -1 =", round(axes["freq_hz"][CROP][-1], 1), "Hz")
    print("repetição max =", round(axes["rep_hz"][-1], 1), "Hz (esperado 50)")
