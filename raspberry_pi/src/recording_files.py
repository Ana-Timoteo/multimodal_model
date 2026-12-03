"""
recording_files.py

Lista as gravacoes manuais que estao na pen (pasta main/), para a
tabela de gravacoes do header.

Cada linha da tabela e' uma gravacao, nao um ficheiro: a gravacao
combinada tem um .mp4 e um .wav com o mesmo nome, e aparece numa linha
so'. Os videos ainda em fragmentado (<nome>_frag.mp4, ver
video_files.py) tem um de tres estados:
  "recording"   -- esta a ser gravado agora;
  "converting"  -- a conversao para o .mp4 final esta a decorrer;
  "interrupted" -- sobrou de uma sessao interrompida. Nao e' convertido
                   sozinho: o site deixa descarrega-lo e converte-lo a
                   pedido (botao "Converter").

Os .wav do Gravar Audio e do Gravar Combinado levam no fim o nome do
microfone (main_combined_<hora>_<microfone>.wav). Com o 2.o microfone
ha dois .wav na mesma gravacao; aparecem na mesma linha, com um link
de download para cada um. Os .wav antigos, sem nome de microfone,
continuam a aparecer como antes.

Os ficheiros em si nao sao servidos por aqui: o main.py serve a pasta
main/ inteira em /recordings/files, e esta lista devolve os caminhos
relativos a essa pasta (por ex. "video/main_video_20260922_171716.mp4").
"""

import os
import re
from datetime import datetime

import camera
import video_files
from config import (
    MAIN_DATA_DIR, MAIN_VIDEO_DIR, MAIN_AUDIO_DIR, MAIN_COMBINED_DIR,
    FRAGMENTED_VIDEO_SUFFIX, FAILED_FRAGMENTED_VIDEO_SUFFIX,
    RECORDINGS_LIST_MAX_ITEMS, MAIN_MICROPHONE_NAME,
)
from second_microphone import clean_microphone_name

# Pasta de cada tipo de gravacao do header.
RECORDING_FOLDERS = {
    "video": MAIN_VIDEO_DIR,
    "audio": MAIN_AUDIO_DIR,
    "combined": MAIN_COMBINED_DIR,
}


# Nome de uma gravacao do header: main_<tipo>_<data>_<hora>, com o nome
# do microfone opcional no fim (so' nos .wav).
RECORDING_NAME_PATTERN = re.compile(
    r"^(main_(?:video|audio|combined)_\d{8}_\d{6})(?:_([A-Za-z0-9-]+))?$"
)


# Separa o nome de um ficheiro (sem extensao e sem o sufixo dos videos
# por converter) no nome da gravacao e no nome do microfone. Devolve
# (nome da gravacao, microfone), com microfone None se nao tiver.
def split_recording_name(file_stem):
    match = RECORDING_NAME_PATTERN.match(file_stem)

    if match is None:
        return file_stem, None

    return match.group(1), match.group(2)


# Le a hora do proprio nome da gravacao (main_video_20260922_171716),
# que e' a hora a que ela comecou. Se o nome nao tiver esse formato, usa
# a data de alteracao do ficheiro.
def get_recording_time(recording_name, file_path):
    name_parts = recording_name.split("_")

    if len(name_parts) >= 2:
        timestamp_text = name_parts[-2] + "_" + name_parts[-1]

        try:
            return datetime.strptime(timestamp_text, "%Y%m%d_%H%M%S")
        except ValueError:
            pass

    return datetime.fromtimestamp(os.path.getmtime(file_path))


# Nome do ficheiro sem extensao e sem o sufixo dos videos por converter.
def get_file_stem(file_name):
    if file_name.endswith(FRAGMENTED_VIDEO_SUFFIX):
        return file_name[:-len(FRAGMENTED_VIDEO_SUFFIX)]

    if file_name.endswith(FAILED_FRAGMENTED_VIDEO_SUFFIX):
        return file_name[:-len(FAILED_FRAGMENTED_VIDEO_SUFFIX)]

    return os.path.splitext(file_name)[0]


# Nome base comum aos ficheiros da mesma gravacao (sem extensao, sem o
# sufixo dos videos por converter e sem o nome do microfone). E' o que
# junta o .mp4 e os .wav de uma gravacao combinada na mesma linha.
def get_recording_key(file_name):
    recording_name, microphone_name = split_recording_name(get_file_stem(file_name))
    return recording_name


# Devolve as gravacoes da pen, da mais recente para a mais antiga, no
# maximo RECORDINGS_LIST_MAX_ITEMS. Cada gravacao traz o tipo, a hora, o
# tamanho, o estado e os caminhos (relativos a pasta main/) do video e
# do audio, conforme os tenha.
def list_recordings():
    recordings_by_key = {}
    recording_fragments = camera.get_recording_fragment_paths()

    for recording_type in RECORDING_FOLDERS:
        folder_path = RECORDING_FOLDERS[recording_type]

        if not os.path.isdir(folder_path):
            continue

        for file_name in os.listdir(folder_path):
            file_path = os.path.join(folder_path, file_name)

            if not os.path.isfile(file_path):
                continue

            # Ficheiro temporario da conversao: ainda nao e' nada.
            if file_name.endswith("_remux.mp4"):
                continue

            recording_name = get_recording_key(file_name)
            key = recording_type + "/" + recording_name

            if key not in recordings_by_key:
                recording_time = get_recording_time(recording_name, file_path)

                recordings_by_key[key] = {
                    "type": recording_type,
                    "name": recording_name,
                    "timestamp": recording_time.isoformat(timespec="seconds"),
                    "size_bytes": 0,
                    "status": "ready",
                    # Caminho do fragmentado (relativo a pasta main/),
                    # so' preenchido nas gravacoes interrompidas.
                    "fragment_path": None,
                    "video_path": None,
                    # audio_path e' o .wav do microfone principal (o que o
                    # "Ver" toca); audio_files tem todos os .wav, com o
                    # nome do microfone de cada um.
                    "audio_path": None,
                    "audio_files": [],
                }

            recording = recordings_by_key[key]
            recording["size_bytes"] = recording["size_bytes"] + os.path.getsize(file_path)

            # Caminho relativo a pasta main/, que e' o que o browser usa.
            relative_path = recording_type + "/" + file_name

            if file_name.endswith(FAILED_FRAGMENTED_VIDEO_SUFFIX):
                recording["status"] = "failed"
            elif file_name.endswith(FRAGMENTED_VIDEO_SUFFIX):
                if os.path.abspath(file_path) in recording_fragments:
                    recording["status"] = "recording"
                elif video_files.is_converting(file_path):
                    recording["status"] = "converting"
                else:
                    recording["status"] = "interrupted"
                    recording["fragment_path"] = relative_path
            elif file_name.endswith(".mp4"):
                recording["video_path"] = relative_path
            elif file_name.endswith(".wav"):
                recording_name, microphone_name = split_recording_name(get_file_stem(file_name))

                recording["audio_files"].append({
                    "microphone": microphone_name,
                    "path": relative_path,
                })

    main_microphone = clean_microphone_name(MAIN_MICROPHONE_NAME)

    for recording in recordings_by_key.values():
        audio_files = recording["audio_files"]

        if len(audio_files) == 0:
            continue

        # O microfone principal (ou um .wav antigo sem nome) primeiro;
        # os outros por ordem de nome.
        audio_files.sort(key=lambda audio_file: (
            audio_file["microphone"] not in (None, main_microphone),
            audio_file["microphone"] or "",
        ))
        recording["audio_path"] = audio_files[0]["path"]

    recordings = list(recordings_by_key.values())
    recordings.sort(key=lambda recording: recording["timestamp"], reverse=True)

    return recordings[:RECORDINGS_LIST_MAX_ITEMS]


# A pasta servida ao browser, para o main.py a montar em /recordings/files.
def get_recordings_root():
    os.makedirs(MAIN_DATA_DIR, exist_ok=True)
    return MAIN_DATA_DIR
