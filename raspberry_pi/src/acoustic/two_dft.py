"""
two_dft.py
Núcleo do método: a 2DFT (transformada de Fourier bidimensional).

Em 3 passos (Fig. 2 do paper):
  1) 1 s de áudio -> janelas curtas (tr=0.04 s) -> espetro de cada uma
     => ESPECTROGRAMA (frequência x tempo).
  2) FFT ao longo do tempo de cada linha de frequência
     => mede a "repetição espectral" (quantas vezes/s o espetro ondula).
  3) Imagem 2D: frequência (y) x repetição espectral (x).

A função two_DFT_Gaussian original não é pública; isto é uma reconstrução
fiel

A representação 2DFT foi obtida aplicando uma FFT temporal a cada bin de frequência do 
espectrograma, permitindo caracterizar a taxa de repetição temporal da energia espectral 
em cada banda acústica.
"""







import numpy as np

# constantes do projeto (iguais ao TDB.m / CCP.m)
SR = 48000           # frequência de amostragem, 48000 amostras = 1 segundo
MF = 4               # controla o grau de sobreposição
TR = 0.04            # temporal resolution 
CROP = slice(3, 60)  # lines ~75..1475 Hz


# Constrói uma janela Gaussiana
def gausswin(n, alpha=2.5):
    index = np.arange(n) - (n - 1) / 2
    window = np.exp(-0.5 * (alpha * index / ((n - 1) / 2)) ** 2)
    return window


# Calcula a 2DFT de um troço de áudio (~1 s).
# Devolve o espectrograma, a 2DFT e um dicionário com os eixos em Hz.
def two_dft(signal, mf=MF, tr=TR, sr=SR):
    signal = np.asarray(signal, dtype=float).ravel()

    window_length = round(tr * sr)            # 0.04 s
    hop = max(1, round(tr / mf * sr))         # 0.01 s vai dar o numero de amostras 
    window_gausswin = gausswin(window_length)

    # 1) espectrograma: espetro de cada janela curta, empilhado em colunas
    spectrogram_columns = []
    last_start = len(signal) - window_length
    for start in range(0, last_start + 1, hop):
        segment = signal[start:start + window_length] * window_gausswin # windowed segment, amostras
        column = np.abs(np.fft.rfft(segment)) # freq desse intervalo de tempo, espectro
        spectrogram_columns.append(column)  # (n_frames, n_freq)

    # mostra que frequências existem em cada janela do áudio
    spectrogram = np.array(spectrogram_columns).T # (n_freq, n_frames)  # matriz de frequências por janelas de amostras, espectrograma

    # 2) FFT ao longo do tempo de cada linha de frequência -> 2DFT
    two_d_transform = np.abs(np.fft.rfft(spectrogram, axis=1)) # (n_freq, n_rep) # repetições espectrais por frequência, 2DFT

    # eixos em Hz
    axes = {  #  np.linspace
        #"freq_hz": np.linspace(0, sr / 2, spectrogram.shape[0]),
        #"rep_hz": np.linspace(0, sr / hop / 2, two_d_transform.shape[1]), # A energia nesta frequência varia periodicamente ao longo do tempo? E a que taxa?
        "freq_hz": np.fft.rfftfreq(window_length, d=1 / sr), # eixo de frequências do espectrograma, 0..24000 Hz
        "rep_hz": np.fft.rfftfreq(spectrogram.shape[1], d=hop / sr), # eixo de repetição espectral, 0..50 Hz
        "window_length": window_length, # comprimento da janela em amostras
        "hop": hop,  # avanço entre janelas consecutivas
    }
    return spectrogram, two_d_transform, axes


# Calcula a 2DFT já cortada em frequência ( ~75..1475 Hz)
# Devolve a 2DFT cortada, a coluna 0 Hz da 2DFT completa (para normalizar)
# e os eixos.
def tdft_extract(signal, sr=SR, mf=MF, tr=TR):
    spectrogram, two_d_transform, axes = two_dft(signal, mf, tr, sr)
    cropped = two_d_transform[CROP, :] # frequências cortadas ~75..1475 Hz
    dc_column = two_d_transform[:, 0] # rep0 for all frequencies
    return cropped, dc_column, axes # (n_freq, n_rep) # repetições espectrais por frequência, 2DFT



if __name__ == "__main__":
    # auto-teste de dimensões
    time = np.arange(0, 1, 1 / SR)
    test_signal = np.sin(2 * np.pi * 110 * (time + 0.02 * np.sin(2 * np.pi * 4 * time)))
    cropped, dc_column, axes = tdft_extract(test_signal)
    print("2DFT cortada:", cropped.shape, "(esperado 57 x 49)")
    print("freq:", round(axes["freq_hz"][CROP][0]), "..",
          round(axes["freq_hz"][CROP][-1]), "Hz")
    print("repetição máx:", round(axes["rep_hz"][-1]), "Hz (esperado 50)")
