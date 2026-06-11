"""
two_dft.py

A função original NÃO está no repositório público
  - a descrição da Fig. 2 do paper (forma de onda -> espectrograma -> 2DFT);
  - as restrições dos eixos no código:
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

# constantes do projeto (iguais ao TDB.m / CCP.m)
SR = 48000          # frequência de amostragem
MF = 4              # multiplication factor (sobreamostragem temporal)
TR = 0.04           # temporal resolution (duração da janela curta)
CROP = slice(3, 60)  # MATLAB 4:60 -> linhas ~75..1475 Hz


"""
Janela Gaussiana (réplica do gausswin do MATLAB).
"""
def gausswin(n, alpha=2.5):

    k = np.arange(n) - (n - 1) / 2
    out = np.exp(-0.5 * (alpha * k / ((n - 1) / 2)) ** 2)
    return out


"""
Calcula a 2DFT de um troço de áudio.
    Parâmetros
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
    spec : ndarray (n_freq, n_frames)
        Espectrograma (magnitude).
    tdft : ndarray (n_freq, n_rep)
        A 2DFT (magnitude). Linhas = frequência (0..sr/2),
        colunas = repetição espectral (0..0.5*MF/tr).
    axes : dict
        Vetores de eixos em Hz, úteis para desenhar com extensão correta.
    """
def two_dft(signal, mf=MF, tr=TR, sr=SR):

    signal = np.asarray(signal, float).ravel()
    win = round(tr * sr)            # 1920 amostras (0.04 s)
    hop = max(1, round(tr / mf * sr))  # 480 amostras (0.01 s)
    w = gausswin(win)

    # 1) espectrograma
    starts = range(0, len(signal) - win + 1, hop)
    cols = [np.abs(np.fft.rfft(signal[i:i + win] * w))
            for i in starts]
    if not cols:
        raise ValueError(f"Sinal curto demais ({len(signal)} amostras) p/ janela {win}.")
    spec = np.array(cols).T # (n_freq, n_frames)

    # 2) FFT no tempo de cada linha -> 2DFT
    tdft = np.abs(np.fft.rfft(spec, axis=1))

    # Eixos (em Hz)
    n_freq = spec.shape[0]
    n_rep = tdft.shape[1]
    freq_axis = np.linspace(0, sr / 2.0, n_freq)          # 0..24000 Hz
    fs_rep = sr / hop                                      # 100 Hz
    rep_axis = np.linspace(0, fs_rep / 2.0, n_rep)         # 0..50 Hz

    axes = {"freq_hz": freq_axis, "rep_hz": rep_axis,
            "win_len": win, "hop": hop}
    
    return spec, tdft, axes


"""
2DFT de um troço, já cortada em frequência (linhas 4:60, ~75-1475 Hz).
    Devolve a 2DFT cortada (57 x n_rep) e a coluna 0 (repetição = 0 Hz)
    da 2DFT COMPLETA, que o TDB.m usa para normalizar pela amplitude.
    """
def tdft_extract(signal, sr=SR, mf=MF, tr=TR):
    
    spec, tdft, axes = two_dft(signal, mf, tr, sr)
    out = tdft[CROP, :], tdft[:, 0], axes
    
    return out


if __name__ == "__main__":
    # auto-teste de dimensões (sinal sintético, só para verificar)
    t = np.arange(0, 1, 1 / SR)
    sig = np.sin(2 * np.pi * 110 * (t + 0.02 * np.sin(2 * np.pi * 4 * t)))
    crop, dc, ax = tdft_extract(sig)

    print("2DFT cortada:", crop.shape, "(esperado 57 x 49)")
    print("freq:", round(ax["freq_hz"][CROP][0]), "..", round(ax["freq_hz"][CROP][-1]), "Hz")
    print("repetição máx:", round(ax["rep_hz"][-1]), "Hz (esperado 50)")
