# M2.6 · Do the auditions fit the character briefs?

**17 of 24 characters had at least one candidate aligned with the provisional voice presentation. Only 7 had one in first place.** The other seven trios each contained an uncertain option. Keep all 24 trios available for listening. There is no basis here for rejecting a trio automatically.

[Aggregate results](summary.json) · [Evaluation code](../../src/kao2koe/compatibility.py) · [Tests](../../tests/test_compatibility.py) · [Previous auditions](../m2_5_auditions/README.md)

## Presentation and casting

We checked all 72 selected auditions. The owner approved private evaluation and using the written adult character briefs as editable starting points. We provisionally mapped woman to feminine and man to masculine. A character's gender does not dictate a voice. No gender was inferred from a portrait. The original VoxCPM2 directions specified register, texture and delivery without a gender constraint.

The first three numeric columns count **recordings**. The last two count **characters** with at least one qualifying recording. “Both” means the same candidate aligned with the presentation proxy and the relative pitch request. The rows below the total show three separate ways of grouping the same pilot.

| Group | Aligned | Possible gender mismatch | Uncertain | At least one aligned | Both |
|---|---:|---:|---:|---:|---:|
| **All** | **24** | **20** | **28** | **17/24** | **9/24** |
| Thai | 10 | 5 | 9 | 5/8 | 4/8 |
| English | 6 | 6 | 12 | 6/8 | 2/8 |
| Japanese | 8 | 9 | 7 | 6/8 | 3/8 |
| Anime | 12 | 8 | 16 | 9/12 | 5/12 |
| Realistic | 12 | 12 | 12 | 8/12 | 4/12 |
| Feminine target | 11 | 9 | 16 | 9/12 | 5/12 |
| Masculine target | 13 | 11 | 12 | 8/12 | 4/12 |

These are automated flags. The owner reported correct speech and some apparent casting mismatches without individual clip ratings. We retained that observation separately. No native listener scores, age judgments, personality ratings, naturalness ratings or final selections were collected. The [65% preference target](../../docs/research-plan.md#does-the-image-improve-casting) remains untested.

### Does the image ranking help?

The top [SigLIP 2 direction](../m2_4_descriptions/README.md) yielded 7 aligned, 8 flagged and 9 uncertain candidates. Four aligned in both presentation and register. Offering three choices added ten characters with a potential presentation match. That is coverage, not a measured preference gain.

As a diagnostic, we reassigned the two feminine and two masculine targets among the four characters in each language × art style block. Each character kept its whole trio, original directions and ranking. Across all 6⁶ = 46,656 assignments, the mean was 7.5 aligned first choices versus 7 observed. Across all ranks, the mean was 22 aligned versus 24 observed. 12,150 assignments (26.0%) equaled or exceeded 24. There is little evidence of a presentation advantage here. This comparison tests association with the written target only. It cannot substitute for a listener comparing a matched voice with a shuffled alternative.

### How reliable are the flags?

1. We used the 36 [M1.3 synthetic readings](../m1_3_benchmark/design.json) as comparison audio. For each output language six voices originated from feminine prompts (indices 1–2 per source language) and six from masculine prompts (3–4). Every comparison uses the same language and sentence as the audition. These are prompt labels, with no ground truth about perceived presentation.
2. For each frozen [speaker encoder](../m1_4_encoders/README.md), we measured mean cosine to the feminine group minus mean cosine to the masculine group. The sign indicates the closer group. We repeated this after omitting each source language's four voices in turn. All eight signs across WavLM and ECAPA-TDNN must agree. Ties or changes give “uncertain”. No pitch threshold or face classifier supplies this label. With only the full pool the counts would be 31 aligned, 30 flagged and 11 uncertain. The choice of reference voices matters.
3. As a check, each of the 36 comparison clips was scored against the eight others remaining after excluding its entire source language. The encoders agreed with the written prompt for 26, agreed against it for 5 and disagreed for 5. The corresponding aligned counts were 10/12 Thai, 7/12 English and 9/12 Japanese. This uses one held-out group, so it checks the direction of the signal without validating the full stability rule. The three readings per voice are related. ECAPA also contributed to M2.5 selection. Both encoders can reflect other traits, including timbre, accent and pitch. Neither was trained here to predict listener judgments.

### Did the recordings follow the written directions?

- **Pitch.** Across the usable clips, median fundamental frequency was 128.4, 160.2 and 221.4 Hz for the low, middle and high requests. Only 9 trios were confidently ordered low < middle < high. Of 72 individual positions, 31 aligned, 17 were out of order and 24 were uncertain.
- **Measurement.** We resampled 48 kHz masters to 16 kHz and ran pYIN every 10 ms. We compared median voiced frequencies for 1,024-sample (60–500 Hz) and 2,048-sample (60–600 Hz) windows. We withheld ten estimates with fewer than 20 voiced frames in either pass, a difference above one semitone or a short-window value at least 490 Hz. We ranked the short-window values only in complete trios. Neighbors less than half a semitone apart stayed uncertain.
- **Pace.** For Breeze, Hush and Velvet we expected a longer line. For Pulse and Spark we expected a shorter one. Of these 40 clips, 21 went in the expected direction, 9 went the other way and 10 were within 5% of the language median. We left the remaining 32 unscored. Duration includes silence and pauses. These exploratory cutoffs and pitch ranks describe delivery only.

## Private listening and next experiment

The offline reviewer preserves the shuffled M2.5 A/B/C labels. Turn off automated checks before judging fit. The optional listening order favors presentation alignment, then correct register position, then avoids opposite pacing, then uses the original image rank. A trio without an aligned candidate gets no recommendation. Overrides change the private recommendation only. An open target disables it. The original aggregate stays fixed. Export private ratings separately from this screen.

[M2.7](../m2_7_presentation/README.md) subsequently compared the unchanged directions with explicit presentation cues under a separate approval. The generation code also supports an open option. Collect blinded judgments of overall fit and perceived presentation separately, with ties and rejection available. Keep wording review separate, especially for Thai. Require separate authorization before new generation, external listening or training.

## Reproduction

The owner verified this local comparison separately from M2.5. Only code and aggregate results are public. No portraits, audio, individual predictions, source briefs, approvals, embeddings or listener files are included. The source material stays under the [data policy](../../docs/data-policy.md). A public checkout can run the unit tests without private data or weights.

For an authorized local replication, retain the M2.1 manifest, M2.5 inputs and masters and the frozen M1.3 grid under `runs/`. Create `runs/m2.6/verification.json` after a fresh rights review. Set `scope` to `private_local_compatibility_including_presentation`, record `reviewer` and `evidence`, link `parent` to the earlier verification ID, list approved character hashes in `assets`, and map each relative path in `compatibility.FILES` to its SHA-256 in `files`. The check detects changed inputs. The reviewer is responsible for scope and expiry.

From the repository root, use Python 3.12 and the existing separate M1.4 environments with local pinned checkpoints. Install the `ecapa` extra in the SpeechBrain environment and `similarity,casting` in the WavLM environment. The latter run used librosa 1.0.0, SciPy 1.18.1 and NumPy 2.5.2.

```bash
"$ECAPA_PYTHON" -m kao2koe.compatibility ecapa --checkpoint /path/to/embedding_model.ckpt
"$WAVLM_PYTHON" -m kao2koe.compatibility wavlm --checkpoint /path/to/wavlm
"$WAVLM_PYTHON" -m kao2koe.compatibility pitch
"$WAVLM_PYTHON" -m kao2koe.compatibility report
python experiments/m2_6_compatibility/build_review.py /private/path/Kao2Koe-M2.5.html
```

The last command is optional. It uses the original local player to build a standalone HTML review and a private CSV. All stages default to `runs/m2.6/` for output. Only inspect and release `summary.json` after confirming that the aggregate release is covered. The browser retains ratings locally where supported. Export them before closing and keep that JSON private.
