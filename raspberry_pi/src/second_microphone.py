"""
second_microphone.py

Grava o 2.o microfone ao mesmo tempo que o microfone principal, nas
gravacoes do header (Gravar Audio e Gravar Combinado), para comparar os
dois microfones.

Usa o arecord num processo a parte, e nao o worker acustico: o 2.o
microfone nunca alimenta o modelo, so' grava para um .wav. Assim, se o
2.o microfone falhar ou for desligado, o microfone principal e o resto
do programa continuam normalmente.

O arecord escreve o cabecalho do .wav certo quando recebe SIGINT, por
isso e' assim que se para a gravacao.
"""

import os
import re
import signal
import subprocess
import time

from config import (
    WORK_DIR, SECOND_MICROPHONE_DEVICE, SECOND_MICROPHONE_SAMPLE_RATE,
)

# Tempo que se espera depois de arrancar o arecord para ver se ele
# abriu o microfone (se o dispositivo nao existir, sai logo).
START_CHECK_SECONDS = 0.7

# Tempo maximo a esperar que o arecord feche o ficheiro ao parar.
STOP_TIMEOUT_SECONDS = 5

_process = None
_recording_path = None
_log_path = os.path.join(WORK_DIR, "second_microphone_arecord.log")


# True se o 2.o microfone estiver configurado no config.py.
def is_configured():
    return SECOND_MICROPHONE_DEVICE is not None and SECOND_MICROPHONE_DEVICE != ""


def is_recording():
    return _process is not None and _process.poll() is None


# Deixa o nome do microfone seguro para o nome do ficheiro: so' letras,
# numeros e "-" (o "_" separa as partes do nome da gravacao).
def clean_microphone_name(microphone_name):
    cleaned_name = re.sub(r"[^A-Za-z0-9-]", "-", microphone_name).strip("-")

    if cleaned_name == "":
        cleaned_name = "mic"

    return cleaned_name


# Ficheiro do kernel com a lista dos cartoes de som, por ex.:
#  3 [Microphone     ]: USB-Audio - Logitech USB Microphone
#  4 [Microphone_1   ]: USB-Audio - Trust GXT 232 Microphone
ALSA_CARDS_PATH = "/proc/asound/cards"


# Devolve o dispositivo ALSA a usar no arecord. Se o config.py ja tiver
# um dispositivo completo (com ":"), usa-o tal como esta. Senao procura
# o cartao cujo nome contem esse texto: os dois microfones USB tem nomes
# curtos parecidos ("Microphone" e "Microphone_1") que trocam conforme a
# ordem em que foram ligados, mas o nome completo nao muda.
def get_alsa_device():
    if ":" in SECOND_MICROPHONE_DEVICE:
        return SECOND_MICROPHONE_DEVICE

    searched_name = SECOND_MICROPHONE_DEVICE.lower()

    try:
        with open(ALSA_CARDS_PATH, "r", encoding="utf-8") as cards_file:
            card_lines = cards_file.readlines()
    except OSError as e:
        raise RuntimeError(f"Could not read the list of sound cards: {e}")

    for line in card_lines:
        match = re.match(r"^\s*(\d+)\s+\[.*\]:\s*(.*)$", line)

        if match is None:
            continue

        card_number = match.group(1)
        card_description = match.group(2)

        if searched_name in card_description.lower():
            return f"plughw:{card_number},0"

    raise RuntimeError(f"Second microphone not found: '{SECOND_MICROPHONE_DEVICE}' is not connected")


def _read_log():
    try:
        with open(_log_path, "r", encoding="utf-8", errors="replace") as log_file:
            return log_file.read().strip()
    except OSError:
        return ""


# Comeca a gravar o 2.o microfone para audio_path. Lanca RuntimeError
# com a mensagem do arecord se nao conseguir abrir o microfone.
def start(audio_path):
    global _process, _recording_path

    if not is_configured():
        raise RuntimeError("Second microphone is not configured (SECOND_MICROPHONE_DEVICE).")

    if is_recording():
        raise RuntimeError("Second microphone is already recording.")

    os.makedirs(WORK_DIR, exist_ok=True)

    alsa_device = get_alsa_device()

    command = [
        "arecord", "-q",
        "-D", alsa_device,
        "-f", "S16_LE",
        "-r", str(SECOND_MICROPHONE_SAMPLE_RATE),
        "-c", "1",
        "-t", "wav",
        audio_path,
    ]

    # Os avisos do arecord vao para um ficheiro, e nao para um pipe: um
    # pipe que ninguem le enche e bloqueia o arecord numa gravacao longa.
    log_file = open(_log_path, "w", encoding="utf-8")

    try:
        process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=log_file)
    finally:
        log_file.close()

    time.sleep(START_CHECK_SECONDS)

    if process.poll() is not None:
        error_text = _read_log()

        # Se o arecord chegou a criar um ficheiro vazio, nao o deixa na pen.
        if os.path.isfile(audio_path) and os.path.getsize(audio_path) <= 44:
            os.remove(audio_path)

        raise RuntimeError(f"Could not open second microphone: {error_text or 'arecord exited'}")

    _process = process
    _recording_path = audio_path
    print("Second microphone recording started:", audio_path)


# Para a gravacao do 2.o microfone. Devolve uma mensagem de aviso se a
# gravacao tiver parado sozinha a meio (ex.: microfone desligado), ou
# None se correu tudo bem.
def stop():
    global _process, _recording_path

    if _process is None:
        return None

    process = _process
    recording_path = _recording_path
    _process = None
    _recording_path = None

    warning_message = None

    if process.poll() is not None:
        # Ja tinha parado antes de lhe pedirmos.
        warning_message = f"Second microphone stopped early: {_read_log() or 'arecord exited'}"
    else:
        process.send_signal(signal.SIGINT)

        try:
            process.wait(timeout=STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            print("WARNING: arecord did not stop, killing it.")
            process.kill()
            process.wait()

    print("Second microphone recording saved:", recording_path)
    return warning_message
