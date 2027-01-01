# English-reference to Hindi movie dubbing with ZONOS3-Small

`zonos3_dub.py` runs an offline dubbing pass for a recording or video:

1. ZONOS3-Small's official **speaker-labelled ASR** transcribes the source (`speaker_labels=true`).
2. [MOSS-Transcribe-Diarize](../../docs/models/moss_transcribe_diarize.md) supplies timestamped speaker turns.
   The two transcripts are aligned by words; ZONOS supplies the words and MOSS anchors their times and voices.
3. One reference clip per diarized speaker is built from that speaker's source turns.
4. ZONOS3-Small translates each turn with its prompted speech-translation mode (`target_language=Hindi`).
5. ZONOS3-Small clones each speaker's reference for the Hindi line, in one native batch session, and places the
   results on a mono 44.1 kHz timeline. Slightly overlong clips are sped up with `atempo`; nothing is time-compressed
   by more than 1.3x by default.

The Python script only orchestrates the native `audiocpp_cli`; every model call is an `audiocpp_cli` invocation.

## Requirements

- An `audiocpp_cli` build containing both `zonos3_small` and `moss_transcribe_diarize`.
- A ZONOS3-Small backbone, its companions `refcomp.gguf`, `wave-encoder.gguf` and the decoder it references, and a
  MOSS-Transcribe-Diarize GGUF. The ZONOS [model documentation](../../docs/models/zonos3_small.md) lists the files
  and build steps.
- `ffmpeg` on `PATH`, and Python 3.10 or newer with the standard library only (no pip packages are needed).

The two loadable tiers built for this example are:

| Backbone | File size | Measured setting on an RTX 5080 16 GB, 47 GB RAM |
|---|---:|---|
| `backbone-hien-q4_k.gguf` | 38.87 GiB | All 12,032 experts; `--moe-cpu-layers 32` |
| `backbone-hien-24g-prune-gsq-rco.gguf` | 25.60 GiB | 7,500 experts; `--moe-cpu-layers 10` |

Both use BF16 dense tensors and F32 routers; the experts are Q4_K. The files are distributed separately from the
source tree, as are the companion files. The 24 GB name is the target GPU class: the 25.6 GiB backbone does not fit a
24 GB card with zero CPU offload. The runtime settings above are measured on a 16 GB card; a 3090 24 GB should need no
more offload, but was not available for measurement here.

## Run

From the audio.cpp repository root:

```bash
python examples/zonos3_small_hindi_dubbing/zonos3_dub.py \
  --cli build/bin/audiocpp_cli \
  --model /models/backbone-hien-24g-prune-gsq-rco.gguf \
  --moss-model /models/moss-transcribe-diarize-q4_k.gguf \
  --input assets/resources/four_speaker_short.wav \
  --out-dir work/four_speaker \
  --backend cuda --device 0 --threads 8 --moe-cpu-layers 10
```

Use `backbone-hien-q4_k.gguf` with `--moe-cpu-layers 32` for the full-expert tier on a 16 GB card. The example input is
a four-speaker English scene. The pipeline also accepts video files; ffmpeg extracts the audio.

Useful controls:

- `--voice-design "warm, confident woman in her thirties; close studio microphone"` uses written-voice TTS
  (`task tts` plus `instruction`) for every turn and ignores the reference clips. Without it, the default is cloning.
- `--style "..."` changes the acting instruction added to each cloning request.
- `--reference-seconds 30` caps each speaker's reference budget. References are built from the longest suitable
  clean source turns, never from the Hindi output.
- `--max-tempo 1.3`, `--no-fit-timeline` control speed fitting. `--max-tts-tokens N` imposes a per-turn frame cap.
- `--seed`, `--max-turns`, `--threads`, `--device`, `--moe-cpu-share`, `--moe-disk-experts` and
  `--moe-cache-size` pass through to the native runtime.
- `--target-language` changes the ZONOS prompt; Hindi is the default.

`--resume` reuses existing resampled audio and ASR files but re-runs the later stages.

## Outputs

| File | Contents |
|---|---|
| `dub_timeline.wav` | 44.1 kHz mono Hindi dub, padded/trimmed to the source duration |
| `subtitles.srt` | Speaker-labelled Hindi subtitles with final timeline bounds |
| `dub_script.json` | Speaker, Hindi text and final bounds per turn |
| `dub_manifest.json` | Source text and timing, Hindi text, TTS/timed WAV paths, references, fit factors, alignment audit |
| `transcript_original.txt` | Source transcript with canonical diarized speakers |
| `translated_hindi.txt` | Hindi translation before TTS, with source intervals |
| `speakers.json` | Per-speaker reference WAV, transcript, chosen turn indices and duration |
| `clips/` | Source turn clips and per-speaker references |
| `dub_tts/` | Native ZONOS output per turn, before any time fitting |
| `work/` | Resampled input, native logs, raw ASR/translation/alignment and batch request JSON |

Final TTS file names are `turn_0001.wav`, ... and use the same indices as the manifest, not the speaker number.

### Speaker labels

The canonical pipeline labels are `speaker:1`, `speaker:2`, ... in order of each MOSS voice's first appearance. MOSS
clusters are used as the voice identity because a compact ZONOS tier can occasionally merge adjacent speaker labels
(the measured 24 GB tier merged the first two voices in one scene). ZONOS's original label is retained in the fusion
audit and its words are kept unchanged. The alignment JSON reports word-match ratio, ZONOS and MOSS turn counts and
the matched-word votes for each MOSS/ZONOS label pair. If a source has no separable voices or MOSS diarization fails,
the fallback is ZONOS's own label.

### Tags, pauses and voice design

The translated text is passed to ZONOS unchanged, so its TTS tags remain available: `[laughs]`/`[sigh]`-style
non-speech tags and `[pause:0.7]` pause tags. Cloning and written voice design both accept them. Pause tags are the
model's prompt vocabulary, not silence inserted by the Python script; no post-hoc silence is added.

The measured feature checks used the 24 GB tier:

- Hindi cloning of `नमस्ते दोस्तों। [laughs] [pause:0.7] आज की फिल्म में आपका स्वागत है।` produced 7.73 s of audio.
  ZONOS ASR with `pauses=true` recovered the two text segments with `[pause:0.85]` between them.
- Hindi TTS with a written speaking-style `instruction` produced 5.60 s, transcribed by ZONOS ASR exactly as
  `सुनो, रात के खाने से पहले सबको अंतिम योजना भेज देना।`
- The full four-speaker Hindi scene had four distinct canonical speakers, four reference clips, four generated turns
  (9.80, 6.27, 7.20 and 7.73 s before fitting), and a 28.00 s dubbed timeline. MOSS transcribed the result as four
  speakers. The run took 184.7 s including ASR, translation, native TTS and mixing.

These checks verify functionality and timing; they are not a listening-test MOS, speaker-similarity or lip-sync
benchmark.

## Limitations

- This is an offline batch workflow. It waits for full source ASR, MOSS diarization, translation and all TTS turns;
  it is not a streaming dubber.
- Translation is ZONOS's prompted speech translation. It can be literal or retain English words. In the measured scene,
  "reviewed" became `दोहराया`, "ridge"/"valley"/"sunrise" were partly transliterated, and the final MOSS check of the
  Hindi dub contained both Devanagari and Latin words. Review translations or substitute a dedicated MT stage before
  production mastering.
- The timeline moves a turn only to its source start. It does not overlap voices, apply pitch-preserving stretch
  beyond the configured `atempo`, or generate music/effects. If a line still overruns its neighbour after the maximum
  tempo, the next line can start under its tail.
- Very short per-speaker material gives a short reference and weaker voice identity. Written voice design avoids that
  dependency but does not clone the source actor.
- Compact ZONOS backbones have less capacity than the full tier. On the measured set, the earlier 5,940-expert Q4_K
  build truncated a long Hindi line; the 7,500-expert build completed it (11.53 s, all three sentences recovered by
  ASR). Long-form generation should be spot-checked with the actual voice and text.
- The final scene used the compact tier with 10 CPU-offloaded MoE layers. Peak Windows commit in the checked long-line
  session was 30.5 GB; use a host with enough free RAM and avoid competing GPU processes. Exact VRAM headroom and
  speed on a 24 GB 3090 were not measured.
