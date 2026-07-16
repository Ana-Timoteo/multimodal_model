import numpy as np
import sounddevice as sd
from scipy import signal
import matplotlib.pyplot as plt

# Parâmetros principais do teste. Ajusta a sampling_rate para a mesma taxa
# usada nas gravações de referência (Hall et al.) para o resultado ser comparável.
SAMPLING_RATE = 44100
SILENCE_DURATION_SECONDS = 5
TEST_DURATION_SECONDS = 10
HORNET_F1_BAND_HZ = (100, 120)
HORNET_HARMONICS_BAND_HZ = (120, 2000)


# Gravar áudio a partir do microfone ligado ao Raspberry Pi.
def record_audio(duration_seconds, sampling_rate, label):
    print("Recording:", label)

    recorded_signal = sd.rec(
        int(duration_seconds * sampling_rate),
        samplerate=sampling_rate,
        channels=1,
        dtype="float64",
    )
    sd.wait()

    audio_signal = recorded_signal[:, 0]  # Converter de matriz (N, 1) para vetor simples.

    return audio_signal


# Calcular a densidade espectral de potência (PSD) usando o método de Welch.
def calculate_power_spectral_density(audio_signal, sampling_rate):
    frequencies, power_spectrum = signal.welch(
        audio_signal,
        fs=sampling_rate,
        nperseg=4096,
    )

    power_spectrum_db = 10 * np.log10(power_spectrum + 1e-12)  # Evitar log de zero.

    return frequencies, power_spectrum_db


# Calcular a energia média, em dB, dentro de uma banda de frequências específica.
def calculate_band_energy_db(frequencies, power_spectrum_db, band_start_hz, band_end_hz):
    band_indices = []

    for index, frequency in enumerate(frequencies):
        if frequency >= band_start_hz and frequency <= band_end_hz:
            band_indices.append(index)

    band_values_db = power_spectrum_db[band_indices]
    band_energy_db = np.mean(band_values_db)

    return band_energy_db


# Guardar um gráfico do espectro com as bandas de interesse assinaladas.
def plot_spectrum(frequencies, silence_spectrum_db, test_spectrum_db, output_path):
    plt.figure(figsize=(10, 5))
    plt.plot(frequencies, silence_spectrum_db, label="Silence (noise floor)")
    plt.plot(frequencies, test_spectrum_db, label="Test recording")
    plt.axvspan(HORNET_F1_BAND_HZ[0], HORNET_F1_BAND_HZ[1], color="orange", alpha=0.3, label="Hornet F1 band")
    plt.axvspan(HORNET_HARMONICS_BAND_HZ[0], HORNET_HARMONICS_BAND_HZ[1], color="green", alpha=0.1, label="Harmonics band")
    plt.xlim(0, 3000)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power (dB)")
    plt.title("Microphone spectrum test")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_path)
    print("Spectrum plot saved to:", output_path)


# Fluxo principal do teste de qualidade do microfone.
def run_microphone_quality_test():
    silence_signal = record_audio(SILENCE_DURATION_SECONDS, SAMPLING_RATE, "silence")
    input("Press Enter and then play the hornet reference sound near the microphone...")
    test_signal = record_audio(TEST_DURATION_SECONDS, SAMPLING_RATE, "test sound")

    silence_frequencies, silence_spectrum_db = calculate_power_spectral_density(silence_signal, SAMPLING_RATE)
    test_frequencies, test_spectrum_db = calculate_power_spectral_density(test_signal, SAMPLING_RATE)

    noise_floor_db = calculate_band_energy_db(
        silence_frequencies, silence_spectrum_db, HORNET_F1_BAND_HZ[0], HORNET_HARMONICS_BAND_HZ[1]
    )

    f1_energy_db = calculate_band_energy_db(
        test_frequencies, test_spectrum_db, HORNET_F1_BAND_HZ[0], HORNET_F1_BAND_HZ[1]
    )

    harmonics_energy_db = calculate_band_energy_db(
        test_frequencies, test_spectrum_db, HORNET_HARMONICS_BAND_HZ[0], HORNET_HARMONICS_BAND_HZ[1]
    )

    snr_f1_db = f1_energy_db - noise_floor_db
    snr_harmonics_db = harmonics_energy_db - noise_floor_db

    print("Noise floor (dB):", round(noise_floor_db, 2))
    print("F1 band energy (dB):", round(f1_energy_db, 2))
    print("Harmonics band energy (dB):", round(harmonics_energy_db, 2))
    print("Estimated SNR in F1 band (dB):", round(snr_f1_db, 2))
    print("Estimated SNR in harmonics band (dB):", round(snr_harmonics_db, 2))

    if snr_f1_db < 10 or snr_harmonics_db < 10:
        print("Warning: SNR below 10 dB. Microphone placement or gain may need adjustment.")
    else:
        print("SNR looks sufficient for acoustic analysis.")

    plot_spectrum(test_frequencies, silence_spectrum_db, test_spectrum_db, "microphone_spectrum_test.png")


if __name__ == "__main__":
    run_microphone_quality_test()