#!/usr/bin/env python3
"""ASR + diarization + Hindi translation + cloned movie dubbing with audio.cpp.

Uses ZONOS3-Small's official prompt-controlled speaker-labelled ASR (and
`target_language=Hindi` for translation), MOSS-Transcribe-Diarize only as the
timestamp/speaker-time anchor, and ZONOS3-Small cloning for each speaker's
Hindi lines.  All model calls run through the native C++ audiocpp_cli binary.

Example:
  python examples/zonos3_small_hindi_dubbing/zonos3_dub.py \
    --cli build-gsq/bin/audiocpp_cli.exe \
    --model model/backbone-hien-q4_k.gguf \
    --moss-model moss/MOSS-Transcribe-Diarize-GGUF/moss-transcribe-diarize-q4_k.gguf \
    --input assets/resources/four_speaker_short.wav \
    --out-dir work/four_speaker \
    --backend cuda --device 0 --threads 8 --moe-cpu-layers 32
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

SPEAKER_TAG = re.compile(r"\[speaker:(\d+)\]", re.IGNORECASE)
WORDS = re.compile(r"[\w']+", re.UNICODE)
SRT_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)")


@dataclass
class Turn:
    index: int
    label: int
    start: float
    end: float
    text: str
    speaker: str = ""
    diarization_speaker: str = ""
    confidence: float = 0.0
    clip: str = ""
    translation: str = ""
    zonos_speaker: str = ""
    reference_wav: str = ""
    tts_wav: str = ""
    timed_wav: str = ""
    fit_factor: float = 1.0
    fields: dict = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


# ------------------------------------------------------------------------------ shell / audio
def run(cmd: list[str], log: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    cmd = [str(x) for x in cmd]
    if log is not None:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w", encoding="utf-8") as handle:
            handle.write("command: " + json.dumps(cmd, ensure_ascii=False) + "\n\n")
            handle.flush()
            result = subprocess.run(cmd, stdout=handle, stderr=subprocess.STDOUT, text=True)
        if check and result.returncode:
            tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-20:])
            raise RuntimeError(f"command failed ({result.returncode}); see {log}\n{tail}")
        return result
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if check and result.returncode:
        raise RuntimeError("command failed: " + " ".join(cmd) + "\n" + result.stdout[-3000:])
    return result


def wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / handle.getframerate()


def wav_rate(path: Path) -> int:
    with wave.open(str(path), "rb") as handle:
        return handle.getframerate()


def normalize_audio(src: Path, dst: Path, ffmpeg: str) -> None:
    run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-vn", "-ar", "44100", "-ac", "1",
         "-c:a", "pcm_s16le", str(dst)])


def trim_wav(src: Path, dst: Path, start: float, end: float, ffmpeg: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-af",
         f"atrim=start={max(0.0, start):.4f}:end={max(start + 0.02, end):.4f},asetpts=PTS-STARTPTS,aresample=44100",
         "-ac", "1", "-c:a", "pcm_s16le", str(dst)])


def concat_wavs(srcs: list[Path], dst: Path, ffmpeg: str, gap: float = 0.15) -> None:
    if not srcs:
        raise ValueError("concat_wavs needs at least one clip")
    cmd = [ffmpeg, "-y", "-loglevel", "error"]
    for src in srcs:
        cmd += ["-i", str(src)]
    filters = []
    labels = []
    for i in range(len(srcs)):
        pad = f",apad=pad_dur={gap:.3f}" if i + 1 < len(srcs) else ""
        filters.append(f"[{i}:a]aresample=44100,aformat=channel_layouts=mono{pad}[a{i}]")
        labels.append(f"[a{i}]")
    filters.append("".join(labels) + f"concat=n={len(srcs)}:v=0:a=1[out]")
    cmd += ["-filter_complex", ";".join(filters), "-map", "[out]", "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
    run(cmd)


def tempo_wav(src: Path, dst: Path, factor: float, ffmpeg: str) -> None:
    factor = min(2.0, max(0.5, factor))
    run([ffmpeg, "-y", "-loglevel", "error", "-i", str(src), "-filter:a", f"atempo={factor:.6f}",
         "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(dst)])


def mix_timeline(clips: list[tuple[Path, float]], duration: float, dst: Path, ffmpeg: str) -> None:
    if not clips:
        raise ValueError("mix_timeline needs at least one clip")
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-t", f"{duration:.3f}",
           "-i", "anullsrc=r=44100:cl=mono"]
    for clip, _ in clips:
        cmd += ["-i", str(clip)]
    filters = []
    labels = ["[0:a]"]
    for i, (_, start) in enumerate(clips, 1):
        delay = max(0, int(round(start * 1000)))
        filters.append(f"[{i}:a]aresample=44100,adelay={delay}:all=1[d{i}]")
        labels.append(f"[d{i}]")
    filters.append("".join(labels) + f"amix=inputs={len(labels)}:duration=longest:normalize=0,apad,atrim=duration={duration:.3f}[out]")
    cmd += ["-filter_complex", ";".join(filters), "-map", "[out]", "-ar", "44100", "-ac", "1", "-c:a", "pcm_s16le", str(dst)]
    run(cmd)


# ------------------------------------------------------------------------------ ASR / diarization fusion
def parse_zonos_turns(text: str) -> list[tuple[int, str]]:
    matches = list(SPEAKER_TAG.finditer(text))
    if not matches:
        text = text.strip()
        return [(1, text)] if text else []
    out = []
    prefix = text[:matches[0].start()].strip()
    if prefix:
        # Rare, but keep unlabelled preamble with the first speaker.
        out.append((int(matches[0].group(1)), prefix))
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end():end].strip()
        if body:
            out.append((int(match.group(1)), body))
    return out


def words(text: str) -> list[str]:
    return WORDS.findall((text or "").casefold())


def load_moss_turns(path: Path, sample_rate: int) -> list[dict]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw.get("turns", []) if isinstance(raw, dict) else raw
    out = []
    for row in rows:
        if "start_sample" in row:
            start = float(row["start_sample"]) / sample_rate
            end = float(row["end_sample"]) / sample_rate
        elif "start" in row:
            start, end = float(row["start"]), float(row["end"])
        else:
            continue
        out.append({"start": start, "end": end, "speaker_id": str(row.get("speaker_id", "")),
                    "text": (row.get("text") or "").strip()})
    return [row for row in out if row["end"] > row["start"] and row["text"]]


def fuse_turns(zonoturns: list[tuple[int, str]], moss: list[dict], duration: float) -> tuple[list[Turn], dict]:
    """Align ZONOS speaker turns to MOSS time anchors by word-sequence matching.

    ZONOS chooses the speaker labels and text; MOSS supplies time boundaries.
    Alignment is global and order-preserving, so independent speaker cluster ids
    from the two models do not need to match.
    """
    if not zonoturns:
        raise ValueError("ZONOS ASR returned no text")
    if not moss:
        raise ValueError("MOSS diarization returned no timestamped turns")
    ztokens: list[tuple[str, int]] = []
    for zi, (_, text) in enumerate(zonoturns):
        ztokens += [(w, zi) for w in words(text)]
    mtokens: list[tuple[str, int]] = []
    for mi, row in enumerate(moss):
        mtokens += [(w, mi) for w in words(row["text"])]
    matcher = difflib.SequenceMatcher(None, [t[0] for t in mtokens], [t[0] for t in ztokens], autojunk=False)
    votes: dict[int, list[int]] = {}

    def vote(mi: int, zi: int, n: int = 1) -> None:
        votes.setdefault(mi, [0] * len(zonoturns))
        votes[mi][zi] += n

    matched = 0
    for a, b, n in matcher.get_matching_blocks():
        for k in range(n):
            _, mi = mtokens[a + k]
            _, zi = ztokens[b + k]
            vote(mi, zi)
            matched += 1
    total_tokens = max(1, min(len(ztokens), len(mtokens)))
    match_ratio = matched / total_tokens

    # Each MOSS turn contributes its timestamp to the ZONOS turn with most matches.
    assigned: dict[int, list[int]] = {}
    unmatched_m: list[int] = []
    cluster_votes: dict[str, list[int]] = {}
    for mi, row in enumerate(moss):
        counts = votes.get(mi)
        if counts and max(counts):
            zi = counts.index(max(counts))
            assigned.setdefault(zi, []).append(mi)
            label = zonoturns[zi][0]
            counter = cluster_votes.setdefault(row["speaker_id"], [0] * len(zonoturns))
            # sum matched tokens to zin for label mapping
            for zj, n in enumerate(counts):
                counter[zj] += n
        else:
            unmatched_m.append(mi)
    # Fall back to nearest in time for unmatched MOSS turns only when they can legally
    # extend a turn; otherwise leave them out of timing.
    spans: list[tuple[float, float] | None] = [None] * len(zonoturns)
    for zi, mis in assigned.items():
        start = min(moss[mi]["start"] for mi in mis)
        end = max(moss[mi]["end"] for mi in mis)
        spans[zi] = (max(0.0, start), min(duration, end))
    # Fill gaps proportionally to text length between anchored neighbours.
    missing_runs = []
    i = 0
    while i < len(spans):
        if spans[i] is not None:
            i += 1
            continue
        j = i
        while j < len(spans) and spans[j] is None:
            j += 1
        missing_runs.append((i, j))
        i = j
    for a, b in missing_runs:
        left = spans[a - 1][1] if a > 0 else 0.0
        right = spans[b][0] if b < len(spans) else duration
        if right < left:
            right = left
        weights = [max(1, len(zonoturns[k][1])) for k in range(a, b)]
        total = sum(weights)
        cursor = left
        for k, weight in zip(range(a, b), weights):
            width = (right - left) * weight / total
            spans[k] = (max(0.0, cursor), min(duration, cursor + width))
            cursor += width
    # Ensure monotonic bounds for the merged output timeline.
    turns = []
    for zi, ((label, text), (start, end)) in enumerate(zip(zonoturns, spans)):
        # Speaker cluster: mapped cluster ids, for audit only.
        clusters = []
        for mi in assigned.get(zi, []):
            clusters.append(moss[mi]["speaker_id"])
        cluster = max(set(clusters), key=clusters.count) if clusters else ""
        counts = votes_count = 0
        for mi, mrow in enumerate(moss):
            if assigned.get(zi) and mi in assigned[zi]:
                counts += len(words(mrow["text"]))
                counts_mi = votes.get(mi)
                if counts_mi:
                    votes_count += counts_mi[zi]
        conf = (votes_count / counts) if counts else 0.0
        turns.append(Turn(index=zi, label=label, start=round(start, 3), end=round(end, 3), text=text,
                          speaker="", zonos_speaker=f"speaker:{label}", diarization_speaker=cluster,
                          confidence=round(conf, 3)))
    # Use MOSS speaker clusters (ordered by first appearance) as the canonical
    # diarization labels. ZONOS supplies the speaker-labelled words; a compact
    # ZONOS tier can occasionally merge two labels, so its label is kept as
    # zonos_speaker for audit without collapsing two diarized voices.
    cluster_to_canonical: dict[str, int] = {}
    for turn in sorted(turns, key=lambda t: t.start):
        cluster = turn.diarization_speaker or turn.zonos_speaker
        if cluster not in cluster_to_canonical:
            cluster_to_canonical[cluster] = len(cluster_to_canonical) + 1
        turn.speaker = f"speaker:{cluster_to_canonical[cluster]}"
    audit = {
        "word_match_ratio": round(match_ratio, 4),
        "zonos_turns": len(zonoturns),
        "moss_turns": len(moss),
        "assigned_moss_turns": sum(len(v) for v in assigned.values()),
        "unmatched_moss_turns": len(unmatched_m),
        "speaker_map_votes": {cluster: {
            f"speaker:{zonoturns[i][0]}": n for i, n in enumerate(counts) if n
        } for cluster, counts in cluster_votes.items()},
    }
    return turns, audit


# ------------------------------------------------------------------------------ prompt construction / post
def sanitize_path_part(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("._") or "id"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.rstrip() + "\n", encoding="utf-8")


def srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ------------------------------------------------------------------------------ main pipeline
class Dubber:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.out = args.out_dir
        self.clips = self.out / "clips"
        self.logs = self.out / "logs"
        self.work = self.out / "work"
        for d in (self.clips, self.logs, self.work, self.out / "dub_tts"):
            d.mkdir(parents=True, exist_ok=True)
        self.cli = args.cli
        self.moss_cli = args.moss_cli or args.cli
        self.ffmpeg = args.ffmpeg
        self.turns: list[Turn] = []

    def zonos_args(self, task: str) -> list[str]:
        args = [self.cli, "--task", task, "--family", "zonos3_small", "--model", str(self.args.model),
                "--backend", self.args.backend, "--device", str(self.args.device),
                "--threads", str(self.args.threads), "--model-spec-override", "embedded"]
        if self.args.moe_cpu_layers:
            args += ["--moe-cpu-expert-layers", str(self.args.moe_cpu_layers)]
        if self.args.moe_cpu_share is not None:
            args += ["--moe-cpu-share", str(self.args.moe_cpu_share)]
        if self.args.moe_disk_experts:
            args += ["--moe-disk-experts", "true", "--moe-expert-cache-size", str(self.args.moe_cache_size)]
        return args

    def moss_args(self) -> list[str]:
        return [self.moss_cli, "--task", "asr", "--family", "moss_transcribe_diarize", "--model", str(self.args.moss_model),
                "--backend", self.args.backend, "--device", str(self.args.device), "--threads", str(self.args.threads)]

    def stage_asr(self) -> None:
        args = self.args
        self.out.mkdir(parents=True, exist_ok=True)
        full = self.out / "audio_44k_mono.wav"
        if args.resume and full.is_file():
            pass
        else:
            print("[1/6] resampling input to 44.1 kHz mono")
            normalize_audio(args.input, full, self.ffmpeg)
        self.full = full
        self.duration = wav_seconds(full)
        ztxt = self.work / "zonos_asr.txt"
        moss_turns = self.work / "moss_turns.json"
        if not (args.resume and ztxt.is_file()):
            print("[2/6] ZONOS official speaker-labelled ASR")
            cmd = self.zonos_args("asr") + ["--audio", str(full), "--request-option", "speaker_labels=true",
                                             "--text-out", str(ztxt)]
            run(cmd, self.logs / "zonos_asr.log")
        if not (args.resume and moss_turns.is_file()):
            print("[3/6] MOSS timestamp diarization anchor")
            run(self.moss_args() + ["--audio", str(full), "--turns-out", str(moss_turns)], self.logs / "moss_asr.log")
        z = ztxt.read_text(encoding="utf-8").strip()
        mosst = load_moss_turns(moss_turns, wav_rate(full))
        turns, audit = fuse_turns(parse_zonos_turns(z), mosst, self.duration)
        self.turns = turns
        write_text(self.out / "transcript_original.txt", "\n".join(
            f"[{srt_time(t.start)} --> {srt_time(t.end)}] [{t.speaker}] {t.text}" for t in turns))
        print(f"      {len(turns)} ZONOS turns, {audit['word_match_ratio']:.1%} word anchor match")
        (self.work / "alignment.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def extract_clips(self) -> None:
        print("[4/6] extracting per-turn audio and per-speaker references")
        for t in self.turns:
            start = max(0.0, t.start - 0.08)
            end = min(self.duration, t.end + 0.08)
            clip = self.clips / f"turn_{t.index + 1:04d}.wav"
            trim_wav(self.full, clip, start, end, self.ffmpeg)
            t.clip = str(clip)
        grouped: dict[str, list[Turn]] = {}
        for t in self.turns:
            grouped.setdefault(t.speaker, []).append(t)
        refs = {}
        ref_budget = min(240.0, float(self.args.reference_seconds))
        for speaker, group in grouped.items():
            # Prefer a natural-turn-length reference; cap total reference at budget.
            choices = [t for t in group if t.duration >= 0.8]
            choices.sort(key=lambda t: (abs(min(t.duration, 12.0) - 7.0), -len(words(t.text))))
            selected, used, transcript = [], 0.0, []
            for t in choices:
                if used + t.duration > ref_budget:
                    continue
                selected.append(t)
                transcript.append(t.text)
                used += t.duration
                if used >= ref_budget - 0.5:
                    break
            if not selected and choices:
                t = min(choices, key=lambda t: abs(t.duration - 7.0))
                selected = [t]
                transcript = [t.text]
            if selected:
                parts = []
                for k, t in enumerate(selected):
                    p = self.work / f"ref_{sanitize_path_part(speaker)}_{k}.wav"
                    trim_wav(self.full, p, max(0.0, t.start - 0.05), min(self.duration, t.end + 0.05), self.ffmpeg)
                    parts.append(p)
                ref = self.clips / f"{sanitize_path_part(speaker)}_reference.wav"
                concat_wavs(parts, ref, self.ffmpeg, gap=0.15)
                refs[speaker] = {"wav": str(ref), "text": " ".join(transcript),
                                 "turns": [t.index for t in selected], "seconds": round(wav_seconds(ref), 3)}
                for t in selected:
                    t.reference_wav = str(ref)
            else:
                refs[speaker] = {"wav": "", "text": "", "turns": [], "seconds": 0.0}
        (self.out / "speakers.json").write_text(json.dumps(refs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.refs = refs

    def stage_translate(self) -> None:
        if not self.turns:
            raise RuntimeError("no turns; run ASR stage first")
        requests = []
        for t in self.turns:
            if self.args.max_turns and t.index >= self.args.max_turns:
                break
            requests.append({"id": f"turn_{t.index + 1:04d}", "audio": str(Path(t.clip).resolve()),
                             "options": {"target_language": self.args.target_language}})
        if not requests:
            raise RuntimeError("no turns selected")
        reqfile = self.work / "translate_requests.json"
        reqfile.write_text(json.dumps(requests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[5/6] ZONOS speech translation to {self.args.target_language} ({len(requests)} turns, one session)")
        txtbase = self.work / "translation.txt"
        run(self.zonos_args("asr") + ["--request-sequence", str(reqfile), "--text-out", str(txtbase)], self.logs / "translate.log")
        for t in self.turns:
            if self.args.max_turns and t.index >= self.args.max_turns:
                continue
            p = txtbase.with_name(f"translation_turn_{t.index + 1:04d}.txt")
            if p.is_file():
                t.translation = p.read_text(encoding="utf-8").strip()
            else:
                print(f"      warning: no translation for turn {t.index + 1}", file=sys.stderr)
        write_text(self.out / "translated_hindi.txt", "\n".join(
            f"[{srt_time(t.start)} --> {srt_time(t.end)}] [{t.speaker}] {t.translation}" for t in self.turns if t.translation))

    def stage_tts(self) -> None:
        if not self.turns:
            raise RuntimeError("no turns; run ASR stage first")
        requests = []
        for t in self.turns:
            if self.args.max_turns and t.index >= self.args.max_turns:
                continue
            if not t.translation or not t.translation.strip():
                continue
            item = {"id": f"turn_{t.index + 1:04d}", "text": t.translation}
            if self.args.voice_design:
                item["options"] = {"instruction": self.args.voice_design}
            else:
                ref = self.refs.get(t.speaker, {})
                if ref.get("wav"):
                    item["voice_ref"] = str(Path(ref["wav"]).resolve())
                    if ref.get("text"):
                        item["reference_text"] = ref["text"]
                    if self.args.style:
                        item["options"] = {"instruction": self.args.style}
            if self.args.max_tts_tokens:
                item["max_tokens"] = self.args.max_tts_tokens
            requests.append(item)
        if not requests:
            raise RuntimeError("no translated turns for TTS")
        seed = self.args.seed
        for item in requests:
            item["seed"] = seed
            seed += 1
        reqfile = self.work / "tts_requests.json"
        reqfile.write_text(json.dumps(requests, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        task = "tts" if self.args.voice_design else "clon"
        print(f"[6/6] ZONOS {task} ({len(requests)} turns, per-speaker references, one session)")
        cmd = self.zonos_args(task) + ["--request-sequence", str(reqfile), "--out-dir", str(self.out / "dub_tts")]
        if self.args.style and self.args.voice_design:
            pass
        run(cmd, self.logs / "tts.log")
        for t in self.turns:
            if self.args.max_turns and t.index >= self.args.max_turns:
                continue
            p = self.out / "dub_tts" / f"turn_{t.index + 1:04d}.wav"
            if p.is_file():
                t.tts_wav = str(p)

    def assemble(self) -> None:
        if not self.turns:
            return
        timeline_items: list[tuple[Path, float]] = []
        rows = []
        for i, t in enumerate(self.turns):
            if not t.tts_wav:
                continue
            next_start = self.turns[i + 1].start if i + 1 < len(self.turns) else self.duration
            slot = max(t.end - t.start, next_start - t.start - 0.06)
            have = wav_seconds(Path(t.tts_wav))
            factor = 1.0
            if self.args.fit_timeline and slot > 0.1 and have > slot + 0.04:
                factor = min(self.args.max_tempo, max(0.85, have / slot))
            if abs(factor - 1.0) > 0.005:
                dst = self.work / f"timed_{t.index + 1:04d}.wav"
                tempo_wav(Path(t.tts_wav), dst, factor, self.ffmpeg)
                t.timed_wav = str(dst)
                t.fit_factor = factor
            else:
                t.timed_wav = t.tts_wav
            actual = wav_seconds(Path(t.timed_wav))
            timeline_items.append((Path(t.timed_wav), t.start))
            rows.append({"index": t.index + 1, "speaker": t.speaker, "source_start": t.start, "source_end": t.end,
                         "original": t.text, "translation": t.translation, "tts_wav": t.tts_wav,
                         "timed_wav": t.timed_wav, "fit_factor": t.fit_factor,
                         "timed_start": t.start, "timed_end": round(t.start + actual, 3),
                         "reference_wav": t.reference_wav})
        if self.args.max_turns:
            rows = rows[:self.args.max_turns]
        if not rows:
            raise RuntimeError("no dubbed turns to assemble")
        mix_timeline(timeline_items, self.duration, self.out / "dub_timeline.wav", self.ffmpeg)
        manifest = {"format": "zonos3-hi-dub-v1", "input": str(self.args.input), "duration_s": round(self.duration, 3),
                    "source_language": self.args.source_language, "target_language": self.args.target_language,
                    "style": self.args.style, "voice_design": self.args.voice_design,
                    "asr": {"model": "ZONOS3-Small", "speaker_labels": True, "timestamp_anchor": "MOSS-Transcribe-Diarize"},
                    "speakers": self.refs, "turns": rows,
                    "alignment": json.loads((self.work / "alignment.json").read_text(encoding="utf-8"))}
        (self.out / "dub_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (self.out / "subtitles.srt").write_text(self.srt_text(rows), encoding="utf-8")
        (self.out / "dub_script.json").write_text(json.dumps([{"speaker": r["speaker"], "text": r["translation"],
                                                                 "start": r["timed_start"], "end": r["timed_end"]} for r in rows],
                                                              ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"      wrote {self.out / 'dub_timeline.wav'}")

    def srt_text(self, rows: list[dict]) -> str:
        pieces = []
        for n, r in enumerate(rows, 1):
            pieces.append(f"{n}\n{srt_time(r['timed_start'])} --> {srt_time(r['timed_end'])}\n[{r['speaker']}] {r['translation']}\n")
        return "\n".join(pieces)

    def run(self) -> None:
        t0 = time.time()
        self.stage_asr()
        self.extract_clips()
        self.stage_translate()
        self.stage_tts()
        self.assemble()
        print(f"done in {time.time() - t0:.1f} s -> {self.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="audio or video file")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="ZONOS3-Small backbone GGUF")
    parser.add_argument("--moss-model", type=Path, required=True, help="MOSS-Transcribe-Diarize GGUF")
    parser.add_argument("--cli", type=Path, required=True, help="audiocpp_cli executable (ZONOS + MOSS built in)")
    parser.add_argument("--moss-cli", type=Path, default=None)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--backend", default="cuda")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--moe-cpu-layers", type=int, default=0)
    parser.add_argument("--moe-cpu-share", type=float, default=None)
    parser.add_argument("--moe-disk-experts", action="store_true")
    parser.add_argument("--moe-cache-size", type=int, default=16)
    parser.add_argument("--source-language", default="en")
    parser.add_argument("--target-language", default="Hindi")
    parser.add_argument("--style", default="Perform as a natural Hindi movie dubbing artist. Match the actor's timbre, age, warmth, breathing and emotional intention; expressive but not theatrical; clear lip-sync-friendly studio delivery.")
    parser.add_argument("--voice-design", default="", help="ignore reference clips and use this written voice description")
    parser.add_argument("--reference-seconds", type=float, default=30.0, help="per-speaker reference budget, max 240 s")
    parser.add_argument("--seed", type=int, default=20270101)
    parser.add_argument("--fit-timeline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-tempo", type=float, default=1.3)
    parser.add_argument("--max-tts-tokens", type=int, default=0)
    parser.add_argument("--max-turns", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for name in ("input", "model", "moss_model", "cli"):
        value = getattr(args, name)
        if not value.is_file():
            parser.error(f"{name.replace('_', '-')} not found: {value}")
    if args.moss_cli is None:
        args.moss_cli = args.cli
    args.out_dir = args.out_dir.resolve()
    Dubber(args).run()


if __name__ == "__main__":
    main()
