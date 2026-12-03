"""
acoustic/audio_takes.py

Takes da aba Áudio (modo "Gravar Deteção Áudio").

Corre dentro do processo do worker acústico, que e' o dono do
microfone: o worker entrega-lhe cada bloco de 1 segundo e diz-lhe se
esse bloco foi classificado como vespa.

Enquanto nao ha deteccao, os blocos vao para um buffer em memoria com
ACOUSTIC_PRE_BUFFER_SECONDS segundos. Quando ha, abre-se um take que
comeca por escrever esse buffer -- ou seja, o ficheiro apanha tambem o
som de ANTES do instante em que a vespa foi classificada.

O take dura TAKE_DURATION_SECONDS e estende-se se houver nova deteccao
perto do fim, tal como os takes de video. Ao fechar, escreve um .json
com o mesmo nome, com os segundos do take em que houve deteccao.
"""

import json
import os
import time
from collections import deque
from datetime import datetime

import numpy as np

import event_log
from acoustic.detection_state import acoustic_status, append_history
from acoustic.safe_wav import SafeWavWriter
from config import (
    ACOUSTIC_PRE_BUFFER_SECONDS, ACOUSTIC_TAKE_DIR,
    TAKE_DURATION_SECONDS, TAKE_EXTEND_WINDOW_SECONDS, TAKE_MAX_DURATION_SECONDS,
)


# Converte um bloco de audio em float (-1..1) para PCM de 16 bits, que
# e' o formato guardado no .wav.
def to_pcm16_bytes(signal_block):
    clipped = np.clip(signal_block, -1.0, 1.0)
    return (clipped * 32767).astype(np.int16).tobytes()


class AudioTakeRecorder:
    """Guarda os ultimos segundos de audio e grava takes com deteccao."""

    def __init__(self, sample_rate):
        self.sample_rate = sample_rate

        # Um bloco por segundo, por isso o numero de blocos e' o numero
        # de segundos de buffer.
        self.pre_buffer = deque(maxlen=ACOUSTIC_PRE_BUFFER_SECONDS)

        self.take_file = None
        self.take_name = None
        self.take_opened_at = 0.0
        self.take_deadline = 0.0
        self.take_start_time = 0.0

        # Segundo do take (0 = inicio do ficheiro) de cada deteccao, e
        # o que foi detetado nesse segundo.
        self.notes = []

        # Quantos blocos ja foram escritos no ficheiro -- e' tambem o
        # segundo em que o proximo bloco vai ficar.
        self.blocks_written = 0

    def is_recording(self):
        return self.take_file is not None

    # Recebe um bloco de 1 segundo. detection e' a entrada do historico
    # dessa classificacao, ou None se o bloco nao foi classificado como
    # vespa.
    #
    # No modo combinado quem manda abrir e fechar e' o motor dos
    # eventos, atraves das flags take_force_open/take_force_close: uma
    # deteccao acustica sozinha nao abre take nenhum (take_only_on_force),
    # senao ficavam ficheiros soltos fora dos eventos.
    def handle_block(self, signal_block, detection):
        pcm_bytes = to_pcm16_bytes(signal_block)

        force_open = acoustic_status["take_force_open"]
        force_close = acoustic_status["take_force_close"]
        only_on_force = acoustic_status["take_only_on_force"]

        if force_open:
            acoustic_status["take_force_open"] = False

            # Evento novo com o take do anterior ainda aberto: fecha-se
            # o anterior e abre-se logo o do evento novo.
            if self.take_file is not None:
                self.close_take()

        if self.take_file is None:
            self.pre_buffer.append(pcm_bytes)

            if not force_open and (detection is None or only_on_force):
                # Nao ha take para abrir nem para fechar.
                acoustic_status["take_force_close"] = False
                return

            # O bloco atual ja vai dentro do buffer que o take escreve.
            self._open_take(detection)

        else:
            if detection is not None:
                self._add_note(self.blocks_written, detection)
                self._extend_if_near_end()

            self.take_file.write_block(pcm_bytes)
            self.blocks_written = self.blocks_written + 1

        acoustic_status["take_recording"] = True

        # Um pedido de fechar que chegou no mesmo bloco do pedido de
        # abrir da um take curtinho, mas nao se perde.
        if force_close:
            acoustic_status["take_force_close"] = False
            self.close_take()
            return

        if time.time() >= self.take_deadline:
            self.close_take()

    def _open_take(self, detection):
        # O modo combinado impoe o nome, para o audio do evento ficar
        # com o mesmo nome do video e das notas desse evento.
        forced_name = acoustic_status["take_force_name"]

        if forced_name is not None:
            self.take_name = forced_name
            acoustic_status["take_force_name"] = None
        else:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.take_name = f"{self.get_take_prefix()}_{timestamp}"

        take_path = os.path.join(self.get_take_dir(), self.take_name + ".wav")

        self.take_file = SafeWavWriter(take_path, sample_rate=self.sample_rate, channels=1)
        self.take_opened_at = time.time()
        self.take_deadline = self.take_opened_at + TAKE_DURATION_SECONDS
        self.notes = []
        self.blocks_written = 0

        # O take comeca com o que estava guardado em memoria: os
        # segundos ANTES da deteccao.
        for buffered_block in self.pre_buffer:
            self.take_file.write_block(buffered_block)
            self.blocks_written = self.blocks_written + 1

        self.pre_buffer.clear()

        # Hora (aproximada) do primeiro segundo do ficheiro: o bloco mais
        # recente do buffer acabou agora, e cada bloco tem 1 segundo.
        # Serve para alinhar este audio com o video do mesmo evento.
        self.take_start_time = self.take_opened_at - self.blocks_written

        # A deteccao que abriu o take esta no ultimo bloco do buffer
        # (o que acabou de ser lido), por isso a nota fica nesse segundo.
        # Num take aberto pelo outro sensor (modo combinado) nao ha
        # deteccao acustica nenhuma para anotar.
        if detection is not None:
            self._add_note(max(0, self.blocks_written - 1), detection)

        acoustic_status["take_recording"] = True
        acoustic_status["take_started_at"] = self.take_opened_at

        event_log.add_event("acoustic", "info", f"Recording take {self.take_name}.")

    def _add_note(self, second, detection):
        self.notes.append({
            "second": second,
            "label": detection["label"],
            "confidence_pct": detection.get("confidence_pct"),
            "timestamp": detection["timestamp"],
        })

    def _extend_if_near_end(self):
        time_left = self.take_deadline - time.time()

        if time_left > TAKE_EXTEND_WINDOW_SECONDS:
            return

        latest_possible_end = self.take_opened_at + TAKE_MAX_DURATION_SECONDS
        self.take_deadline = min(time.time() + TAKE_DURATION_SECONDS, latest_possible_end)

    # Fecha o take, escreve as notas e poe a linha no historico.
    def close_take(self):
        if self.take_file is None:
            return

        self.take_file.close()
        self.take_file = None

        duration_seconds = self.blocks_written
        take_dir = self.get_take_dir()
        notes_name = self.take_name + ".json"
        notes_path = os.path.join(take_dir, notes_name)

        notes_content = {
            "take": self.take_name + ".wav",
            "take_start_time": datetime.fromtimestamp(self.take_start_time).isoformat(timespec="seconds"),
            "pre_buffer_seconds": ACOUSTIC_PRE_BUFFER_SECONDS,
            "detections": self.notes,
        }

        try:
            with open(notes_path, "w", encoding="utf-8") as notes_file:
                json.dump(notes_content, notes_file, indent=2)
        except Exception as e:
            event_log.add_event("acoustic", "error", f"Could not write take notes: {e}")

        take_name = self.take_name

        # No modo combinado quem escreve o historico e' o motor do
        # combinado, que sabe se o outro sensor confirmou ou nao.
        if take_dir == ACOUSTIC_TAKE_DIR:
            history_entry = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "mode": "take",
                "label": "asian_hornet",
                "detection_count": len(self.notes),
                "duration_seconds": duration_seconds,
                "file": "take_detecao/" + take_name + ".wav",
                "notes_file": "take_detecao/" + notes_name,
            }
            append_history(history_entry)

        acoustic_status["last_take_name"] = take_name
        acoustic_status["last_take_dir"] = take_dir
        acoustic_status["last_take_seconds"] = duration_seconds
        acoustic_status["last_take_detections"] = len(self.notes)

        event_log.add_event(
            "acoustic", "info",
            f"Take ready: {take_name}.wav ({duration_seconds}s, "
            f"{len(self.notes)} detection(s))"
        )

        self.take_name = None
        self.notes = []
        self.blocks_written = 0

        acoustic_status["take_recording"] = False
        acoustic_status["take_started_at"] = None

    # Pasta e prefixo do nome dos takes. Por omissao sao os da aba
    # Audio; o modo combinado aponta-os para a pasta do evento.
    def get_take_dir(self):
        take_dir = acoustic_status["take_output_dir"]

        if take_dir is None:
            return ACOUSTIC_TAKE_DIR

        return take_dir

    def get_take_prefix(self):
        take_prefix = acoustic_status["take_name_prefix"]

        if take_prefix is None:
            return "acoustic_take_detecao"

        return take_prefix

    # Chamada quando o modo e' desligado (ou a app fecha): o que ja
    # estava gravado fica guardado.
    def reset(self):
        self.close_take()
        self.pre_buffer.clear()
