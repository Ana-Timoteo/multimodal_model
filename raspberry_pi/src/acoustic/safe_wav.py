"""
acoustic/safe_wav.py

Escrita de .wav resistente a interrupcoes abruptas (corte de energia,
kill -9). O soundfile normal (usado antes) so' escreve o cabecalho
correto (tamanho do ficheiro, numero de amostras) quando o ficheiro e'
fechado como deve ser -- um SIGKILL nunca da essa hipotese a nenhum
codigo, nem sequer a um "finally", por isso o resultado ficava com 0
amostras legiveis, so' o cabecalho inicial (44 bytes), mesmo que
segundos de audio tivessem sido escritos antes de morrer.

Em vez disso, aqui o cabecalho e' reescrito a CADA bloco, com o
tamanho ja' correto ate' esse ponto, seguido de flush() -- por isso, a
qualquer momento entre dois blocos, o ficheiro ja' foi entregue ao
sistema operativo com o cabecalho certo. Isto basta para sobreviver a
um kill -9 do processo (o que ja' foi entregue ao SO nao se perde so'
por o processo morrer) -- nao protege de um corte de energia real,
nesse caso o que ainda estiver so' no cache do SO perde-se na mesma.
Decisao deliberada: nao faz fsync() a cada bloco, para nao forcar uma
escrita fisica ao disco por segundo (mais lento, mais desgaste da pen
USB) so' para cobrir um cenario (corte de energia) que isto nao
resolve de qualquer forma.
"""

import os
import struct


class SafeWavWriter:

    def __init__(self, path, sample_rate, channels=1, bits_per_sample=16):
        self.sample_rate = sample_rate
        self.channels = channels
        self.bits_per_sample = bits_per_sample
        self._data_bytes = 0
        self._file = open(path, "wb")
        self._write_header()

    def _write_header(self):
        byte_rate = self.sample_rate * self.channels * self.bits_per_sample // 8
        block_align = self.channels * self.bits_per_sample // 8

        self._file.seek(0)
        self._file.write(b"RIFF")
        self._file.write(struct.pack("<I", 36 + self._data_bytes))
        self._file.write(b"WAVE")
        self._file.write(b"fmt ")
        self._file.write(struct.pack(
            "<IHHIIHH", 16, 1, self.channels, self.sample_rate,
            byte_rate, block_align, self.bits_per_sample
        ))
        self._file.write(b"data")
        self._file.write(struct.pack("<I", self._data_bytes))

    # Escreve mais um bloco de amostras PCM_16 (bytes ja' no formato
    # certo) e atualiza o cabecalho de imediato, com flush() a seguir
    # -- isto entrega o bloco ao sistema operativo de imediato (em vez
    # de ficar parado no buffer interno do Python), o que ja' basta
    # para sobreviver a um kill -9 do processo. Nao faz fsync(): isso
    # forcaria uma escrita fisica ao disco a cada bloco, mais lento e
    # com mais desgaste da pen -- nao protege de um corte de energia
    # real (o que ainda estiver so' no cache do SO perde-se nesse
    # caso), so' de o proprio processo ser morto.
    def write_block(self, pcm_bytes):
        self._file.seek(0, os.SEEK_END)
        self._file.write(pcm_bytes)
        self._data_bytes += len(pcm_bytes)

        self._write_header()
        self._file.flush()

    def close(self):
        self._file.close()
