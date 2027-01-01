# ZONOS3-Small Hi-En Q4_K and GSQ-RCO validation

Measured on 2027-01-01 on an **RTX 5080 16 GB** with 47.4 GB visible RAM. The target host discussed for delivery was
an RTX 3090 24 GB with 80 GB RAM; it was not available for these measurements. The CUDA build uses `sm_86` and
`sm_120` and was made from this branch with `zonos3_small` and `moss_transcribe_diarize`.

## Models

| File | Size | SHA-256 |
|---|---:|---|
| `backbone-hien-q4_k.gguf` | 41,734,604,672 B (38.868 GiB) | `6AE36054351104936ADCCF7386368F227A302BCA9D33D0B76400DB3D5BDCE9FE` |
| `backbone-hien-24g-prune-gsq-rco.gguf` | 27,487,430,592 B (25.600 GiB) | `B4041D2414296AEC482DEF02627A5219B6C41E355E81D0E3613F7C193FDF5D60` |

Both are runnable ZONOS backbones with embedded specs:

- **Full-expert Q4_K:** all 47 MoE layers have 256 experts (12,032 total) and top-8 routing. Q4_K is applied to the
  expert banks; dense matrices, the audio/text heads and embeddings are BF16, and routers are F32. The full-size
  `zac.gguf` decoder is referenced. Experts were quantized from the artifact's Q8 banks; the BF16 dense tensors came
  from `lm_dense.safetensors`. This is a full-expert Q4_K model, not a Q4_K quantization of the BF16 expert copy.
- **Hi-En 24 GB tier:** 7,500 Q4_K experts, 117–234 per layer, same Q4_K/BF16/F32 split, with the compact
  `zac-keep2.gguf` decoder referenced by its embedded spec. Its per-layer budget comes from the existing 24 GB
  GSQ-RCO tier, and the final selection is TTS-routing-weighted with half-quotas for each language. It retains 99.94%
  Hindi and 99.94% English of the source tier's routed TTS mass (routing-mass coverage, not accuracy). Details and
  calibration measurements are in the workspace `calibration/README.md`.

The 25.600 GiB compact file is intentionally named for its GPU class rather than a zero-offload footprint. It needs CPU
expert offload; on the 16 GB test card, 10 MoE layers were offloaded. Peak Windows commit observed for the
7,500-expert long-line session was 30.5 GB. The full tier used 32 CPU-offloaded layers on the 16 GB card. Exact
minimum offload on a 24 GB 3090 was not measured.

## Code changes exercised

- GSQ-RCO backbones can carry a different expert count per MoE layer. Router width and banks follow each layer, the
  staged cache cap uses the smallest layer, and optional up/gate zero-padding (640 → 768) is accepted while down
  remains 640-wide.
- `output_text.weight` is optional for TTS-only files; full tiers still expose the text head for ASR/translation.
- The converter has Q4_K expert output and per-layer `--expert-selection`. Selection compacts up/gate/down banks,
  router weights and router bias together. A small ggml bridge supplies the Q4_K quantizer missing from the Python
  `gguf` wheel. Windows positional-read and read-copy fixes were needed for correct Q8 source reads.
- `zonos3_small.routing_stats_file` records per-layer/expert routed mass and hit counts when a session closes. The
  JSON was validated on calibration batches; it is a measurement aid and off by default.
- The Hi-En dubbing example calls only the native CLI for models. ZONOS official speaker-labelled ASR and prompted
  translation are followed by MOSS timing-voice anchoring and ZONOS per-speaker cloning.

## Validation

| Check | Tier and settings | Result |
|---|---|---|
| Known Hindi ASR | Full Q4_K, 32 CPU layers | Exact transcript of `hi_ca_short_001.wav`: `रुको, इसी ने कहा था ना कि इसके रईस दोस्त हैं?`; 19 tokens, 2.05 s wall warmed. |
| Hindi cloning | Full Q4_K, English reference, seed 20261229, 32 CPU layers | 4.93 s output from `नमस्ते दोस्तों। आज की फिल्म में आपका स्वागत है।`; ASR returned the line with only punctuation difference; 18.46 s wall. |
| Prompted translation | Full Q4_K, first four-speaker scene turn, `target_language=Hindi`, 32 CPU layers | All three sentences translated and decoded to a stop token in 74 tokens; 24.68 s decode, 28.85 s wall. |
| Official speaker labels | Full Q4_K, four-speaker asset, `speaker_labels=true`, 32 CPU layers | Four distinct labels `speaker:1..4`, full source text, 99 tokens. |
| Hindi cloning | Earlier 5,940-expert 24 GB build | Short line generated 4.20 s, but longer lines truncated. |
| Hindi cloning | Final 7,500-expert tier, 10 CPU layers | Long line generated 11.53 s; the final scene batch generated all four Hindi turns (9.80, 6.27, 7.20, 7.73 s). |
| Long-line recovery | 7,500-expert tier, 10 CPU layers | Target had three sentences; ASR recovered all three (`... स्टूडियो में फिर से स्वागत है। ... सोलर फॉरकास्ट देखे, बैक अप रेडियो का परिक्षन करे, और कल के रूट पर सहमत हों।`). |
| Tags and pauses | 24 GB tier, Hindi clone, `[laughs] [pause:0.7]`, `pauses=true` | 7.73 s audio; ASR with pause marking returned two text segments separated by `[pause:0.85]`. |
| Written voice design | 24 GB tier, `task tts` with Hindi text and a speaking-style `instruction` | 5.60 s audio; ASR returned the full requested Hindi sentence. |
| Full Hindi scene dub | 24 GB tier, 10 CPU layers, native ASR → MOSS → translation → cloning | 28.00 s timeline from a 27.98 s source; four canonical speakers, four references, four turns. Batch wall time 184.7 s. MOSS found four speaker clusters in the Hindi mix. |

Final Hindi/dub artifacts for the scene are under `work/four_final` in the workspace: `dub_timeline.wav`,
`subtitles.srt`, `dub_script.json`, `dub_manifest.json`, source/Hindi text, per-turn clips and references, and the
MOSS check. Before time fitting the four ZONOS turns were 9.80, 6.27, 7.20 and 7.73 s; three were sped up by
`atempo` factors 1.19, 1.20 and 1.30 to fit. The timeline is 28.00 s.

For the compact tier, ZONOS's raw transcript left the first scene voice unlabelled and merged it into `speaker:2`.
ZONOS still supplied all words and the other two labels. Word alignment to MOSS's four clusters gave 100% matched
anchor words and the pipeline assigned canonical speakers by MOSS cluster (first appearance), while retaining the
original ZONOS label for audit. This produced four references and four distinct voices in the final mix. The
full-expert Q4_K tier labelled all four voices correctly without that recovery step.

The final compact scene's Hindi translation is intelligible but not perfect: for example "reviewed" became
`दोहराया`, and some words stayed Latin (`Solar`, `forecast`, `backup`, `radio`, `East ridge`, `valley`, `sunrise`,
`Route map`, `fog zone`). The final MOSS transcription of the dub reflects that code-mixing and changed some Hindi
forms. These are translation/generation limitations, not timeline or speaker-assignment failures. No listening-test
MOS, speaker-similarity score, WER benchmark or lip-sync metric was measured.

## Reproduce the main checks

Windows used `PATH=F:\cuda13\bin;F:\cuda13\bin\x64;%PATH%` for the CUDA runtime.

```powershell
# Four-speaker source -> Hindi timeline, 24 GB tier on the 16 GB host
.\.venv\Scripts\python.exe audio.cpp\examples\zonos3_small_hindi_dubbing\zonos3_dub.py `
  --cli audio.cpp\build-gsq\bin\audiocpp_cli.exe `
  --model model\backbone-hien-24g-prune-gsq-rco.gguf `
  --moss-model moss\MOSS-Transcribe-Diarize-GGUF\moss-transcribe-diarize-q4_k.gguf `
  --input audio.cpp\assets\resources\four_speaker_short.wav `
  --out-dir work\four_final --backend cuda --device 0 --threads 8 --moe-cpu-layers 10

# Q4_K build (Q8 expert source, BF16 dense)
$env:ZONOS_Q4K_SHIM = "F:\ZONOS-small-gguf\audio.cpp\build-gsq\ggml_quantize_shim.dll"
.\.venv\Scripts\python.exe audio.cpp\tools\gguf\zonos3_small_convert.py `
  --artifact C:\ZONOS-artifact\zonos3 --out-dir out-hien-24g --only backbone `
  --experts q4_k --dense bf16 --model-spec model\zonos3_small_compact_spec.json `
  --expert-selection calibration\selection_hien_24g.json --threads 14
```

The full Q4_K command uses the repository full spec and omits `--expert-selection`. Both Q4_K builds embed their spec;
inference uses `--model-spec-override embedded`. Companion files (`refcomp.gguf`, `wave-encoder.gguf`, and the
referenced decoder) must sit beside the backbone.

`backbone-hien-16g-prune-gsq-rco.gguf` (4,000 experts, 15.35 GiB) remains in the workspace from earlier work. It is
optional; optimization stopped when the requested focus became the 24 GB tier.
