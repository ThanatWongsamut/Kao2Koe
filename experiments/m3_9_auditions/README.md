# M3.9 · Can one voice work for both portraits?

[Aggregate results](results.json) · [Voice design](run.py) · [Scoring](review.py) · [Private player](export.py) · [Tests](../../tests/test_cross_style.py)

## Decision

**Seven of 12 characters had the same favorite voice for both portraits.** One AI reviewer (Codex) rated each of those seven voices strong in both styles. Four characters had different favorites but shared at least one possible voice. For one character all three voices sounded too young for the realistic portrait.

Start human review with the whole panel, with the AI choices hidden. Of the seven agreements, one Thai recording contains an extra speech fragment after a pause. Hold that master. The other six are promising audition references pending human listening, pronunciation checks and permission for further use. No training labels were approved.

| Language | Roles | Same strong favorite | Different favorites | Pick for only one portrait | At least one shared possible or strong voice |
|---|---:|---:|---:|---:|---:|
| Thai | 4 | 2 | 1 | 1 | 3 |
| English | 4 | 3 | 1 | 0 | 4 |
| Japanese | 4 | 2 | 2 | 0 | 4 |
| **Total** | **12** | **7** | **4** | **1** | **11** |

**Why the number needs caution.** The low, measured direction won 7 anime and 8 realistic picks. The brighter direction won 5 and 3. The middle direction never won. A preference for one delivery can produce agreement across styles even if the faces do little to guide casting. The same AI reviewer had seen the briefs and M3.8 results, and could recognize repeated voices. The ratings are subjective and dependent. A useful control for the next study is to offer the same trio for an unrelated, age-matched character and compare choices.

Two differences stood out. Some realistic portraits suggested more maturity or restraint than the corresponding anime views. For some older characters, even the most mature take sounded too young or too stiff. The selected cast favors visually consistent pairs. Four different roles per language and one sentence each cannot support a language ranking.

## Audio checks

We generated 108 takes locally and selected 36 unique recordings totaling 111.68 seconds. One raw take triggered an automated technical flag and none of the 36 selections did. Median within-trio ECAPA cosine was 0.310 and the maximum was 0.573 across 36 comparisons. All fell below the exploratory 0.75 threshold. This measures relative speaker separation. It cannot establish perceived fit.

| Normalized transcript matches out of 12 | Medium first take | Medium selected | Small first take | Small selected |
|---|---:|---:|---:|---:|
| Thai | 0 | 6 | 0 | 0 |
| English | 12 | 12 | 12 | 12 |
| Japanese | 9 | 12 | 10 | 12 |
| **Total** | **21** | **30** | **22** | **24** |

Whisper medium contributed to selection. Whisper small was an independent check on that selection, although both belong to the same model family. Review the Thai wording with a fluent listener, particularly กุญแจ and โต๊ะ. Transcript differences alone cannot separate recognition errors from pronunciation errors. Medium returned the intended line even for the take with an extra syllable. The reviewer also heard unusual pauses and noisy starts. Casting fit and usable audio need separate decisions.

## Protocol

Use the 12 [M3.8](../m3_8_pairs/README.md) roles that cleared the visual screen and retrieved each other in both directions with full images and crops. Keep the same three WAV masters for both styles. Each role gets one audition language, with four roles each in Thai, English and Japanese. Use the short [M2.4 script](../m2_4_descriptions/bank.json) about keys by the door. This tests cross-style casting on a single utterance. It does not test multilingual identity preservation.

- Condition the pinned VoxCPM2 on each written adult brief's age, role and expression. Vary the performance from low and deliberate through conversational to light and brisk. No reference audio, image adapter, previous user feedback or style-specific prompts enter generation.
- Render three independent seeds per direction using the [MLX voice designer](../../src/kao2koe/audition_mlx.py) with CFG 2, ten steps and a 64-patch limit. The CPU codec writes mono 48 kHz, 24-bit PCM. A direction is a prompt, so different seeds may change the speaker.
- Apply the [M2.5 selector](../m2_5_auditions/README.md) to all 27 trios per role. In order, minimize technical flags, normalized Whisper medium edits, ECAPA pairs with cosine at least 0.75, maximum cosine and take indices. Whisper small stays outside selection. This prioritizes intelligibility and speaker separation before any fit judgment.
- Present one portrait at a time. Six anime and six realistic portraits appear first. After 11 intervening cards the same voices reappear in different positions with the other portrait. Match choices by WAV digest. Hide prompts, character numbers, technical scores and prior choices during playback.
- Judge apparent age, vocal tone and expression. Score each voice poor (0), possible (1) or strong (2). Pick a highest-rated candidate or reject all three if all are poor. A shared favorite requires the same nonempty pick. A shared strong fit requires a 2 in both views for the same recording, even if another voice wins a tie. Count each character once per outcome and keep rejections in the denominator.

The private player uses the same level-matched 48 kHz PCM preview for both views. The AI review used 16 kHz copies of those previews and single-portrait cards with shuffled A/B/C labels. Each of the 72 voice–portrait combinations received a rating. Individual notes and recordings stay private. The original takes and ratings remain unchanged by any later listening edits.

## Local reproduction

Use an authorized M3.8 private ZIP as `runs/m3.9/source.zip`. Record the local scope `private_m39_auditions`, the archive SHA-256 and the basis for permission in `grant.json` under the keys `scope`, `archive` and `evidence`. Check [use permissions](../../docs/data-policy.md) separately before any future reuse. Keep the private inputs, audio, features, reviews and exported media out of Git.

Follow the [M2.5 environment setup](../m2_5_auditions/README.md) with the same cached weights. Run the ECAPA stage in the separate SpeechBrain environment. Use FFmpeg and Pillow for the player.

```sh
python -m experiments.m3_9_auditions.run prepare
python -m experiments.m3_9_auditions.run render
python -m experiments.m3_9_auditions.run decode
python -m experiments.m3_9_auditions.run medium /path/to/medium.pt
python -m experiments.m3_9_auditions.run small /path/to/small.pt
python -m experiments.m3_9_auditions.run ecapa /path/to/embedding_model.ckpt
python -m experiments.m3_9_auditions.run select
python -m experiments.m3_9_auditions.export runs/m3.9/listen
python -m experiments.m3_9_auditions.review score /path/to/completed-review.json
python -m unittest discover -s tests
```

Open the standalone HTML file in a browser. Ratings stay in memory until exported. Complete all 24 cards for a scorable export. The final screen identifies the recordings in the WAV ZIP. The optional `review form` command produces an empty JSON template for a separate review. Positions are zero-based with −1 for rejection. Do not combine AI and human judgments. For the separate [annotated view](notes.py), add a `note` string per answer in the private AI form and supply a private `flags.json` mapping flagged WAV basenames to comments. Run `python -m experiments.m3_9_auditions.notes runs/m3.9/notes.html` to build it.
