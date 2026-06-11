"""
preprocess.py — Segmentação baseada em anotações Label Studio (Hall et al. 2025)
Lê data/annotations/{split}/annotations_export.json
Extrai segmentos puros, guarda em data/processed/
Data augmentation APENAS no split de treino, só para classes sub-representadas.
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

# ── Configuração ──────────────────────────────────────────────────────────────
SR = 9603
N_SAMPLES = 1024          # 106.7 ms por janela
MIN_DURATION_S = 1.0      # Hall et al. 2025: descartar segmentos < 1 s

LABEL_MAP = {
    "vespa": 0,
    "abelha": 1,
    "fundo": 2,
}
N_CLASSES = 3

VALID_CLASSES = set(LABEL_MAP.keys())
DISCARD_CLASSES = {"sobreposicao", "ruido_externo", "incerto"}

BASE = Path(__file__).resolve().parent.parent
DATA_RAW = BASE / "data" / "raw"
DATA_ANN = BASE / "data" / "annotations"
DATA_PROC = BASE / "data" / "processed"

random.seed(42)
np.random.seed(42)


# ── Leitura de anotações Label Studio ────────────────────────────────────────

def load_annotations_from_labelstudio(json_path: Path) -> list:
    """
    Lê JSON exportado do Label Studio e devolve lista de dicionários:
      [{"ficheiro": "video1.wav", "inicio_s": 3.2, "fim_s": 7.8, "classe": "vespa"}, ...]

    Descarta automaticamente:
      - classes sobreposicao / ruido_externo / incerto
      - segmentos com duração < 1 segundo
      - anotações sem campo 'labels' ou com lista vazia
    """
    with open(json_path, encoding="utf-8") as fh:
        tasks = json.load(fh)

    records = []
    n_discarded_class = 0
    n_discarded_short = 0
    n_discarded_malformed = 0

    for task in tasks:
        # ── nome do ficheiro de áudio ─────────────────────────────────────
        audio_field = task.get("data", {}).get("audio", "")
        # Label Studio pode devolver URL completo, caminho absoluto ou só nome
        ficheiro = Path(audio_field).name          # extrai apenas o basename
        if not ficheiro:
            n_discarded_malformed += 1
            continue

        # ── anotações da primeira (ou única) tarefa ───────────────────────
        annotations = task.get("annotations", [])
        if not annotations:
            continue

        results = annotations[0].get("result", [])

        for result in results:
            value = result.get("value", {})

            # Ignora regiões que não sejam de áudio temporal
            if "start" not in value or "end" not in value:
                continue

            labels = value.get("labels", [])
            if not labels:
                n_discarded_malformed += 1
                continue

            classe = labels[0].strip().lower()
            inicio = float(value["start"])
            fim = float(value["end"])
            duracao = fim - inicio

            if classe in DISCARD_CLASSES:
                n_discarded_class += 1
                continue

            if classe not in VALID_CLASSES:
                # classe desconhecida — avisa mas não conta como descartada
                print(f"  [AVISO] Classe desconhecida ignorada: '{classe}'")
                continue

            if duracao < MIN_DURATION_S:
                n_discarded_short += 1
                continue

            records.append({
                "ficheiro": ficheiro,
                "inicio_s": inicio,
                "fim_s": fim,
                "classe": classe,
            })

    print(f"  [{json_path.name}]  "
          f"{len(records)} anotações válidas | "
          f"descartadas por classe: {n_discarded_class} | "
          f"curtas (<1 s): {n_discarded_short} | "
          f"malformadas: {n_discarded_malformed}")

    return records


# ── Utilitários de áudio ──────────────────────────────────────────────────────

def _remove_silence(y: np.ndarray) -> np.ndarray:
    intervals = librosa.effects.split(y, top_db=25)
    if len(intervals) == 0:
        return y
    return np.concatenate([y[s:e] for s, e in intervals])


def _normalize_peak(y: np.ndarray) -> np.ndarray:
    peak = np.max(np.abs(y))
    return y / peak if peak > 1e-6 else y


def _segment(y: np.ndarray) -> list:
    """Janelas de N_SAMPLES sem sobreposição."""
    return [
        y[i: i + N_SAMPLES]
        for i in range(0, len(y) - N_SAMPLES + 1, N_SAMPLES)
    ]


# ── Augmentation ──────────────────────────────────────────────────────────────

def _augment(y: np.ndarray) -> list:
    """Gera variantes aumentadas de um segmento de N_SAMPLES."""
    variants = []

    # Pitch shift ±2 semitons
    for steps in (-2, 2):
        try:
            shifted = librosa.effects.pitch_shift(y, sr=SR, n_steps=steps)
            seg = (
                shifted[:N_SAMPLES]
                if len(shifted) >= N_SAMPLES
                else np.pad(shifted, (0, N_SAMPLES - len(shifted)))
            )
            variants.append(seg.astype(np.float32))
        except Exception:
            pass

    # Time stretch 0.9× e 1.1×
    for rate in (0.9, 1.1):
        try:
            stretched = librosa.effects.time_stretch(y, rate=rate)
            variants.extend(_segment(stretched))
        except Exception:
            pass

    # Ruído gaussiano SNR ≈ 20 dB
    power = np.mean(y ** 2)
    noise_std = np.sqrt(max(power, 1e-10) / (10 ** (20 / 10)))
    noisy = np.clip(y + np.random.normal(0, noise_std, len(y)), -1.0, 1.0)
    variants.append(noisy.astype(np.float32))

    return variants


# ── Extracção de áudio a partir das anotações ─────────────────────────────────

def _extract_windows(records: list, wav_dir: Path) -> tuple:
    """
    Dado o resultado de load_annotations_from_labelstudio(), carrega os WAVs
    e extrai janelas de N_SAMPLES.

    Retorna:
        segments  — {classe: [array_1024, ...]}
        stats     — {classe: {"anotado_s": float, "usado_s": float}}
    """
    segments: dict = {c: [] for c in LABEL_MAP}
    stats: dict = {c: {"anotado_s": 0.0, "usado_s": 0.0} for c in LABEL_MAP}

    # Agrupa por ficheiro para carregar cada WAV uma vez
    by_file: dict = defaultdict(list)
    for rec in records:
        by_file[rec["ficheiro"]].append(rec)

    for ficheiro, file_recs in by_file.items():
        wav_path = wav_dir / ficheiro
        if not wav_path.exists():
            # Tenta sem extensão e adiciona .wav
            wav_path = wav_dir / (Path(ficheiro).stem + ".wav")
        if not wav_path.exists():
            print(f"  [AVISO] WAV não encontrado: {ficheiro}")
            continue

        try:
            y_full, _ = librosa.load(wav_path, sr=SR, mono=True)
        except Exception as exc:
            print(f"  [ERRO] Não foi possível carregar {wav_path}: {exc}")
            continue

        for rec in file_recs:
            classe = rec["classe"]
            inicio, fim = rec["inicio_s"], rec["fim_s"]
            duracao = fim - inicio

            stats[classe]["anotado_s"] += duracao

            s_idx = int(inicio * SR)
            e_idx = int(fim * SR)
            y_seg = y_full[s_idx:e_idx]

            y_seg = _remove_silence(y_seg)
            if len(y_seg) < N_SAMPLES:
                continue

            y_seg = _normalize_peak(y_seg)

            windows = _segment(y_seg)
            segments[classe].extend(windows)
            stats[classe]["usado_s"] += len(windows) * N_SAMPLES / SR

    return segments, stats


def _print_stats(stats: dict, segments: dict, json_name: str) -> None:
    print(f"\n  Estatísticas de extracção — {json_name}:")
    for classe in LABEL_MAP:
        n = len(segments[classe])
        print(
            f"    {classe:8s}: {stats[classe]['anotado_s']:7.1f}s anotados → "
            f"{stats[classe]['usado_s']:7.1f}s usados → {n:5d} janelas"
        )
        if 0 < n < 50:
            print(f"    [AVISO] '{classe}' tem apenas {n} janelas (< 50)!")
        elif n == 0:
            print(f"    [AVISO] '{classe}' sem janelas disponíveis.")


def _save_segments(segs: list, out_dir: Path, prefix: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, seg in enumerate(segs):
        sf.write(out_dir / f"{prefix}_{i:05d}.wav", seg, SR)


# ── Pipeline principal ────────────────────────────────────────────────────────

def run_preprocessing(split: str) -> None:
    ann_dir = DATA_ANN / split
    wav_dir = DATA_RAW / split
    proc_dir = DATA_PROC / split

    if not ann_dir.exists():
        print(f"[ERRO] Pasta de anotações não existe: {ann_dir}")
        return

    json_files = sorted(ann_dir.glob("*.json"))
    if not json_files:
        print(f"[AVISO] Nenhum JSON em {ann_dir}")
        return

    print(f"\n{'='*62}")
    print(f" Split: {split.upper()}")
    print(f"{'='*62}")

    all_segs: dict = {c: [] for c in LABEL_MAP}
    all_stats: dict = {c: {"anotado_s": 0.0, "usado_s": 0.0} for c in LABEL_MAP}

    for json_path in json_files:
        records = load_annotations_from_labelstudio(json_path)
        segs, stats = _extract_windows(records, wav_dir)
        _print_stats(stats, segs, json_path.name)

        for c in LABEL_MAP:
            all_segs[c].extend(segs[c])
            all_stats[c]["anotado_s"] += stats[c]["anotado_s"]
            all_stats[c]["usado_s"] += stats[c]["usado_s"]

    # Totais se houver mais do que um JSON
    if len(json_files) > 1:
        print(f"\n  TOTAL ({split}):")
        for classe in LABEL_MAP:
            n = len(all_segs[classe])
            print(
                f"    {classe:8s}: {all_stats[classe]['anotado_s']:7.1f}s anotados → "
                f"{all_stats[classe]['usado_s']:7.1f}s usados → {n:5d} janelas"
            )

    # Augmentation apenas no treino, equilibra classes sub-representadas
    if split == "train":
        counts = {c: len(all_segs[c]) for c in LABEL_MAP}
        max_count = max(counts.values()) if any(counts.values()) else 0

        print(f"\n  Augmentation — contagens antes: {counts}")

        for classe in LABEL_MAP:
            n = counts[classe]
            if n == 0 or n >= max_count:
                continue
            print(f"    A aumentar '{classe}' ({n} → ~{max_count})...")
            needed = max_count - n
            extra: list = []
            idx = 0
            while len(extra) < needed:
                seg = all_segs[classe][idx % n]
                extra.extend(_augment(seg))
                idx += 1
            all_segs[classe].extend(extra[:needed])

        counts_after = {c: len(all_segs[c]) for c in LABEL_MAP}
        print(f"  Augmentation — contagens depois: {counts_after}")

    # Guardar em disco
    print(f"\n  A guardar janelas em {proc_dir} ...")
    for classe, segs in all_segs.items():
        if not segs:
            continue
        _save_segments(segs, proc_dir / classe, prefix=f"{split}_{classe}")
        print(f"    {classe}: {len(segs)} janelas guardadas")

    print(f"\n  Split '{split}' concluído.")


if __name__ == "__main__":
    for sp in ("train", "test"):
        run_preprocessing(sp)
