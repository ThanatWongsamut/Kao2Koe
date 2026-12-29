# M2.5 · Three VoxCPM2 auditions per character

**72 candidates for 24 characters.** The private run used the 12 anime and 12 realistic synthetic portraits from [M2.1](../m2_1_characters/README.md). We assigned four portraits per style to each language. Every character received three new voices reading the same line in its assigned language.

[Aggregate results](summary.json) · [Job planning and selection](../../src/kao2koe/auditions.py) · [Batched VoxCPM2 generation](../../src/kao2koe/audition_mlx.py) · [Tests](../../tests/test_auditions.py)

[M2.6 follow-up](../m2_6_compatibility/README.md) checks presentation, register and pace under a separate private evaluation approval.

## What to review

Each language has 24 selected recordings. Counts below are full-line transcript matches after [M1.6 normalization](../../src/kao2koe/robustness_results.py). The first-take baseline uses the first seed for each of the 72 directions. Whisper medium contributed to selection. Whisper small was held out.

| Audition language | Medium first → selected | Small first → selected | Selected clips with either mismatch |
|---|---:|---:|---:|
| Thai | 5 → 9 | 0 → 0 | 24 |
| English | 24 → 24 | 24 → 23 | 1 |
| Japanese | 21 → 23 | 20 → 23 | 2 |
| **Total** | **50 → 56** | **44 → 46** | **27** |

**Review the Thai line before using it for casting judgments.** The two recognizers often differed on กุญแจ and โต๊ะ. All 24 selected Thai takes were identified as Thai by both models. Differences in spelling, recognition and actual pronunciation can all affect the metric. Each language used only one sentence. These numbers cannot establish language-wide performance.

The 72 selected masters total 229.92 seconds. Five raw takes triggered technical flags, including four long recordings and one language detection mismatch. None of the selected takes triggered a technical flag. There were 72 different file hashes. The median within-panel ECAPA cosine was 0.133 and the maximum was 0.499 across 72 pairs. None reached the exploratory 0.75 review threshold. This screen does not establish that listeners perceive three distinct voices, that all 72 identities differ across panels or that any candidate fits the character.

## From image to audition

1. The project owner confirmed the applicable permissions for this private run. We retained the original intake record and added a separate, scoped verification linked to all 24 original checksums. It covers local preprocessing, SigLIP extraction, voice descriptions and private VoxCPM2 auditions. MiniMax H3-Image material was excluded. Keep the register and any derived data private. This run grants no training, external processing, public sample distribution or listener-study permission.
2. We processed each full portrait with [M2.2](../m2_2_preprocessing/README.md) and extracted one 768-dimensional vector with [M2.3](../m2_3_siglip/README.md). We used only the portrait condition. The unchanged [M2.4 bank](../m2_4_descriptions/bank.json) supplied one low, one middle and one high register per character. All 12 directions appeared. The most frequent first choice was Breeze for 9 of 24 characters. The selected directions and assigned languages produced 32 distinct text prompts.
3. For each character, we generated three independent takes of each direction, **216 raw takes** overall. We used voice-design mode without a reference WAV, CFG 2.0, ten steps and a 64-patch limit. The pinned model was [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2/tree/32279effe8c19989596f05d353d1447f51d9e915). We adapted the M1 MLX implementation for padded text-only input. Each row uses a separate CPU-generated noise stream. After sorting IDs, seed = 250000 + 100 × character index + 10 × direction index + take index, all zero-based.
4. On Apple silicon, nine FP16 batches of 24 were grouped by language and take. The original CPU FP32 codec decoded 48 kHz mono masters. Samples were attenuated only when necessary to keep peak amplitude at or below 0.98 before 24-bit PCM export. Decoding stopped after 35 files under memory pressure. We finished generation, verified completed files by checksum and resumed decoding from the saved patches. All 216 files were recovered without rerendering.
5. We transcribed with Whisper medium and small using separate language detection and forced-language greedy decoding without text hints. We ran the pinned M1.4 ECAPA encoder on 16 kHz copies. The selector compared all 27 possible trios per portrait. It minimized, in order, technical flags, total normalized medium transcript edits, number of within-trio ECAPA pairs at or above 0.75, largest pair cosine and the tuple of take numbers. Technical flags cover a near-silent take, length cap, duration outside 1.2–6.4 seconds or language detection mismatch in medium. These cutoffs are working heuristics for the short scripts. There is no reference speaker in this stage, so ECAPA measures relative separation within a trio.
6. The local player shuffles presentation order per character. We matched MP3 preview levels within each panel using FFmpeg integrated loudness, targeting −21 LUFS or lower to preserve 2 dB of peak headroom before encoding. The WAV masters retain their original levels. The saved identity for a future multilingual test must be an explicitly selected, approved WAV. Repeating the voice description cannot guarantee the same speaker.

## Reproduce on approved local material

The original images, grants, per-character decisions, audio and embeddings stay outside Git. The [unit tests](../../tests/test_auditions.py) run without downloading models. For the private experiment, complete M2.2 through M2.4 using approved development portraits and `--condition portrait`. Use the report as `runs/m2.5/descriptions.json`. Prepare a separate `audition-review.json` beside it with the report digest and 24 character entries. The following incomplete example is on hold.

```json
{
  "descriptions_sha256": "<SHA-256 of descriptions.json>",
  "characters": {
    "example01": {
      "rights_id": "pending",
      "valid_through": "YYYY-MM-DD",
      "h3_derived": null,
      "voice_audition": "hold",
      "domain": "anime",
      "language": "th"
    }
  }
}
```

Use only verified private evidence. Each eligible record needs a rights ID, an inclusive UTC expiry, an explicit false H3 flag, an approved voice_audition decision, a style (anime or realistic) and the assigned audition language (th, en or ja). Confirm the underlying records remain active before each stage. The [data policy](../../docs/data-policy.md) governs all derived recordings.

Use Python 3.12 on Apple silicon. Cache the pinned VoxCPM2 snapshot locally first. Use the M1.4 ECAPA weights and the multilingual Whisper medium and small checkpoints from M1.7. Install the ECAPA extra in a separate environment with the portraits extra. The commands below assume its Python executable is in the variable `ECAPA_PYTHON`. Run sequentially to reduce peak memory. The working directory is the repository root.

```sh
python -m pip install -e '.[portraits,apple,voxcpm,similarity]'
python -m unittest discover -s tests
python -m kao2koe.auditions prepare
python -m kao2koe.audition_mlx
python -m kao2koe.auditions decode
"$ECAPA_PYTHON" -m kao2koe.auditions ecapa --checkpoint /path/to/embedding_model.ckpt
python -m kao2koe.auditions medium --checkpoint /path/to/medium.pt
python -m kao2koe.auditions select
python -m kao2koe.auditions small --checkpoint /path/to/small.pt
python -m kao2koe.auditions audit
```

Use a fresh run directory for new trials and pass `--root` consistently to both modules to change the default. Only the decoder supports resuming completed WAVs. The private `selection.json` records raw take diagnostics and chosen clip IDs. The private `candidates.json` adds the independent transcript audit. Only the aggregate `summary.json` is intended for repository review. For the casting study, clear listening rights separately and assess speech quality independently from voice fit.
