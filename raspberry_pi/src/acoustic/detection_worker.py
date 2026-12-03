import datetime
import io
import os
import signal
import time
from math import gcd

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

import event_log
from config import ACOUSTIC_INPUT_DEVICE, AUDIO_INPUT_LATENCY_SECONDS
from acoustic.two_dft import SR
from acoustic.detection import load_model, classify_window
from acoustic.safe_wav import SafeWavWriter
from acoustic.audio_takes import AudioTakeRecorder
from acoustic.detection_state import (
    acoustic_status, append_history, update_cumulative_counts,
    publish_hornet_event, publish_audio_stream_chunk
)


class _StopRequested(Exception):
    pass


# SIGTERM (enviado por Process.terminate(), ao desligar a app) por
# omissao mata o processo sem correr nenhum codigo Python -- se
# estivesse a meio de uma gravacao, o .wav ficava com o cabecalho por
# fechar (ficheiro invalido). Isto converte o SIGTERM numa excecao, para
# o "finally" la em baixo conseguir fechar o ficheiro antes de sair.
def _handle_stop_signal(signum, frame):
    raise _StopRequested()


def resample_ratio(native_sample_rate):
    common_divisor = gcd(SR, native_sample_rate)
    up = SR // common_divisor
    down = native_sample_rate // common_divisor
    return up, down


# Tenta abrir o microfone diretamente a SR=48000 Hz (a taxa do
# modelo) -- se o hardware suportar (ex.: o Trust GXT 232, que aceita
# 44100 e 48000, confirmado com "arecord --dump-hw-params"), elimina
# todo o passo de resample. So' cai para a taxa nativa do dispositivo
# (com resample) se o pedido a 48000 Hz falhar. Devolve o stream ja
# iniciado e a taxa efetivamente usada.
def _open_input_stream():
    try:
        input_stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32", device=ACOUSTIC_INPUT_DEVICE,
            latency=AUDIO_INPUT_LATENCY_SECONDS
        )
        input_stream.start()
        print(f"Microphone opened directly at {SR} Hz -- no resampling needed.")
        return input_stream, SR

    except Exception as e:
        print(f"Could not open microphone at {SR} Hz ({e}); "
              f"falling back to the device's native rate.")

    device_info = sd.query_devices(ACOUSTIC_INPUT_DEVICE, "input")
    native_sample_rate = int(round(device_info["default_samplerate"]))

    input_stream = sd.InputStream(
        samplerate=native_sample_rate, channels=1,
        dtype="float32", device=ACOUSTIC_INPUT_DEVICE,
        latency=AUDIO_INPUT_LATENCY_SECONDS
    )
    input_stream.start()

    return input_stream, native_sample_rate


# Se o microfone for desligado a meio de uma gravacao do header, este
# processo termina e o sensor_monitor.py arranca outro quando o
# microfone voltar. O ficheiro que estava a ser gravado fica como esta;
# a gravacao continua num ficheiro novo com "-parteN" no fim do nome,
# para nunca escrever por cima do que ja estava gravado.
def get_continuation_path(recording_path):
    if not os.path.exists(recording_path) or os.path.getsize(recording_path) <= 44:
        return recording_path

    base_path, extension = os.path.splitext(recording_path)
    part_number = 2

    while True:
        candidate_path = f"{base_path}-parte{part_number}{extension}"

        if not os.path.exists(candidate_path):
            return candidate_path

        part_number = part_number + 1


# O PortAudio guarda a lista de dispositivos de quando foi iniciado. O
# sounddevice e' importado no processo principal, antes de este processo
# ser criado, por isso a lista herdada pode ser antiga (sem o microfone
# que acabou de ser ligado outra vez). Reiniciar o PortAudio aqui volta
# a ler os dispositivos.
def _refresh_audio_devices():
    if hasattr(sd, "_terminate") and hasattr(sd, "_initialize"):
        try:
            sd._terminate()
            sd._initialize()
        except Exception as e:
            print("Warning: could not refresh audio devices:", e)


# Processo unico que abre o microfone e alimenta tanto a classificacao
# como a gravacao em ficheiro, a partir da MESMA captura -- em vez de
# dois processos a tentar abrir o mesmo dispositivo de audio ao mesmo
# tempo (a maioria do hardware de captura nao permite isso).
#
# Corre sempre, desde o arranque da app (ver lifespan no main.py).
# Classificar e gravar sao apenas flags em acoustic_status, lidas a
# cada iteracao do ciclo -- ligar/desligar cada uma delas nao arranca
# nem mata nenhum processo, so muda o que este ciclo faz com o bloco
# de audio que acabou de ler.
def run_worker():
    signal.signal(signal.SIGTERM, _handle_stop_signal)

    model = load_model()

    _refresh_audio_devices()

    # Sem microfone o processo termina aqui; o sensor_monitor.py avisa
    # no site e volta a tentar de MICROPHONE_RETRY_SECONDS em
    # MICROPHONE_RETRY_SECONDS segundos.
    try:
        input_stream, native_sample_rate = _open_input_stream()
    except Exception as e:
        print("ERROR: could not open microphone:", e)
        return

    acoustic_status["microphone_last_block_time"] = time.time()
    window_length_native = native_sample_rate  # 1 segundo de amostras, a taxa em uso

    # A classificacao precisa sempre de SR=48000 Hz (o modelo foi
    # treinado a essa taxa); a gravacao guarda-se sempre na taxa em
    # uso, sem perdas.
    needs_resample = native_sample_rate != SR
    if needs_resample:
        up, down = resample_ratio(native_sample_rate)
        print(f"Microphone native rate is {native_sample_rate} Hz, "
              f"resampling to {SR} Hz for classification (up={up}, down={down}).")

    print("Acoustic capture ready.")

    recording_file = None
    current_recording_path = None
    # Nome pedido pelo main.py (recording_filename). Pode ser diferente
    # do ficheiro real, se a gravacao continuar num "-parteN".
    current_recording_request = None
    last_classification_time = 0.0

    # Takes da aba Audio: guarda os ultimos segundos em memoria e grava
    # quando ha deteccao (ver acoustic/audio_takes.py).
    take_recorder = AudioTakeRecorder(native_sample_rate)

    try:
        print("Acoustic capture listening "
              "(detection and recording controlled by shared flags).")

        while True:
            try:
                audio_block, overflowed = input_stream.read(window_length_native)
            except Exception as e:
                # Normalmente e' o microfone desligado da USB. O processo
                # termina (o "finally" fecha os ficheiros) e o
                # sensor_monitor.py trata de o voltar a arrancar.
                print("ERROR: microphone read failed:", e)
                break

            if overflowed:
                print("WARNING: audio buffer overflowed.")

            # Sinal de vida para o sensor_monitor.py.
            acoustic_status["microphone_last_block_time"] = time.time()

            signal_native = audio_block[:, 0]

            # CLASSIFICACAO (so' se a deteccao estiver ligada, e so' se
            # ja tiver passado detection_interval_seconds desde a
            # ultima classificacao -- o bloco continua a ser lido de
            # qualquer forma, para a gravacao/stream nao pararem, so'
            # nao e' sempre classificado).
            now = time.time()
            detection_interval = acoustic_status["detection_interval_seconds"]

            # Preenchido mais abaixo se este bloco for classificado
            # como vespa -- e' o que faz abrir/prolongar um take.
            hornet_detection = None

            if acoustic_status["detection_enabled"] and now - last_classification_time >= detection_interval:
                last_classification_time = now

                if needs_resample:
                    signal_for_model = resample_poly(signal_native, up, down)
                else:
                    signal_for_model = signal_native

                try:
                    classification_start = time.perf_counter()
                    label, df_x, df_y, confidence_pct = classify_window(signal_for_model, SR, model)
                    acoustic_status["classification_duration_seconds"] = time.perf_counter() - classification_start
                except Exception as e:
                    print("ERROR classifying window:", e)
                    label = None

                if label is not None:
                    timestamp = datetime.datetime.now().isoformat()
                    acoustic_status["latest_label"] = label
                    acoustic_status["latest_timestamp"] = timestamp
                    update_cumulative_counts(label)

                    if label == "asian_hornet":
                        history_entry = {
                            "timestamp": timestamp,
                            "mode": "detection",
                            "label": label,
                            "df_x": float(df_x),
                            "df_y": float(df_y),
                            "confidence_pct": confidence_pct,
                        }

                        # No modo "Gravar Deteção Áudio" a linha do
                        # historico e' a do take (uma por take, com o
                        # ficheiro), por isso nao se poe outra aqui.
                        if not acoustic_status["take_mode_enabled"]:
                            append_history(history_entry)

                        publish_hornet_event(history_entry)
                        hornet_detection = history_entry

                        event_log.add_event(
                            "acoustic", "detection",
                            f"Hornet detected ({confidence_pct:.0f}%)"
                            if confidence_pct is not None else "Hornet detected"
                        )

            # TAKES (aba Audio e modo combinado). O abrir e o fechar
            # a pedido do modo combinado sao tratados la dentro, a
            # partir das flags em acoustic_status.
            if acoustic_status["take_mode_enabled"]:
                try:
                    take_recorder.handle_block(signal_native, hornet_detection)
                except Exception as e:
                    event_log.add_event("acoustic", "error", f"Error recording take: {e}")
                    take_recorder.reset()

            elif take_recorder.is_recording():
                take_recorder.reset()

            # GRAVACAO (so' se estiver ligada)
            recording_enabled = acoustic_status["recording_enabled"]
            recording_filename = acoustic_status["recording_filename"]

            if recording_enabled:
                if recording_file is None or recording_filename != current_recording_request:
                    if recording_file is not None:
                        recording_file.close()
                        print("Recording saved:", current_recording_path)

                    # Nunca escreve por cima de um ficheiro que ja tem audio
                    # (acontece quando o microfone volta a meio de uma
                    # gravacao).
                    recording_path = get_continuation_path(recording_filename)

                    if recording_path != recording_filename:
                        event_log.add_event(
                            "recording", "info",
                            f"Recording continues in {os.path.basename(recording_path)}"
                        )

                    recording_file = SafeWavWriter(
                        recording_path, sample_rate=native_sample_rate, channels=1
                    )
                    current_recording_path = recording_path
                    current_recording_request = recording_filename
                    print("Recording started:", recording_path)

                pcm16 = np.clip(signal_native, -1.0, 1.0)
                pcm16 = (pcm16 * 32767).astype(np.int16)
                recording_file.write_block(pcm16.tobytes())

            else:
                if recording_file is not None:
                    recording_file.close()
                    print("Recording saved:", current_recording_path)
                    recording_file = None
                    current_recording_path = None
                    current_recording_request = None

            # STREAM DE AUDIO AO VIVO (so' se estiver ligado)
            # Cada bloco de 1s vira um .wav pequeno em memoria, para o
            # browser conseguir descodificar e tocar sozinho (ver
            # /audio_feed/chunk no main.py).
            if acoustic_status["audio_stream_enabled"]:
                wav_buffer = io.BytesIO()
                sf.write(wav_buffer, signal_native, native_sample_rate,
                         subtype="PCM_16", format="WAV")
                publish_audio_stream_chunk(wav_buffer.getvalue())

    except _StopRequested:
        pass

    finally:
        # Um take a meio fica guardado com o que ja tem.
        take_recorder.reset()

        if recording_file is not None:
            recording_file.close()
            print("Recording saved (on shutdown):", current_recording_path)

        # Com o microfone desligado, parar o stream tambem pode falhar.
        try:
            input_stream.stop()
            input_stream.close()
        except Exception as e:
            print("Warning: could not close microphone stream:", e)
