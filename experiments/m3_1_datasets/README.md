# M3.1 · Which data can teach a character to sound right?

**Start M3.3 with Japanese synthetic personas and new, independently reviewed artwork.** AItuber has multiple sentences per role, a voice reference and a link to a written character concept. LAION's synthetic character subset is a promising second pool for English audition retrieval. Neither provides a verified portrait for each voice. We found no ready-to-train collection in this audit spanning both visual styles and Thai, English and Japanese.

This is a source and quality audit. **Zero pairs were admitted for training.** No weights were fitted, no voices were cloned and no M2 material was reused. The licenses below describe the publishers' stated terms. Our decisions apply the [project data policy](../../docs/data-policy.md) to this particular use. They do not determine someone else's legal rights.

[Aggregate measurements](results.json) · [Language estimates](language.json) · [Audit code](audit.py) · [Reproduction](REPRODUCE.md) · [Tests](../../tests/test_dataset_audit.py)

## What we actually checked

| Source | Evidence inspected | What a row connects | Decision |
|---|---|---|---|
| [Kizuna Intelligence AItuber Persona Voices JA](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA/tree/f2221e7044df45647f279bc4d5bbc54370547372) | All 25 shard indexes, all 195 source concepts, 300 decoded WAVs | Persona, voice description, reference or line | First candidate for an original-art pilot |
| [LAION 6K](https://huggingface.co/datasets/laion/6k-diverse-reference-voices/tree/5c470e318465b90b69e28ebe4558e67c95e023ff) | All 6,064 index rows, all 4,008 character audio files | Descriptive tags and three renders of one demo | Resolve source terms before an English retrieval pilot |
| [Neosapience TA2.0](https://huggingface.co/datasets/neosapience/TA2.0_animation_dataset/tree/d1e554cede78d0830349e1fbfb19f7e2a011460b) | All 11,255 metadata rows and video paths | Avatar animation and driving speech | Exclude from positive casting labels |
| [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc) | Complete Git tree, no participant media | Actor video and WAV by take | Hold for separate consent review |

A synchronized video shows who moves with a line. It does not establish that listeners would cast that voice for the character. A speaker recording also does not confer permission to synthesize new dialogue. We evaluate those questions separately.

## Japanese pilot candidate

The [voice card](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA/blob/f2221e7044df45647f279bc4d5bbc54370547372/README.md) declares 20,793 examples. The pinned files contain **20,598 rows**, comprising 195 references, 1,950 original lines, 8,964 descriptive lines and 9,489 emotional lines. The discrepancy is 195. Its cause is unknown. The only blank scripts belong to the references.

- **Pairing.** Every persona has one reference. Each normalized name appears in its source concept when joined by zero-based row position as documented. Only two of 195 internal `_row_index` values equal that position. There are 191 distinct normalized names. Pin the source revision and use `persona_index` with a name check. Joining by internal index or name alone risks incorrect pairs.
- **Leakage.** The 20,403 spoken lines give 14,321 distinct persona–script combinations. One script occurs 49 times within a persona. There are 11–530 rows per persona but at least ten distinct scripts per persona. Balance sampling by persona, deduplicate scripts before splitting, and keep related voices and artwork together. Only one normalized text spans multiple personas, so comparisons across voices need new shared scripts or explicit controls for wording.
- **Audio.** We decoded the first 100 rows in shards 0, 12 and 24. These cover only five personas. All 297 dialogue clips were mono at 44.1 kHz with median duration 6.60 s. All three references were mono at 24 kHz. No exact decoded duplicates appeared within either group. One dialogue clip was shorter than 3 s. Thirty reached full scale and 64 had at least three consecutive samples near full scale. These overlapping indicators warrant listening for distortion. They cannot establish audible clipping or a corpus-wide failure rate.
- **Terms.** Credit Kizuna Intelligence under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The separately linked [DataPilot concepts](https://huggingface.co/datasets/DataPilot/AItuber-Personas-Japan/tree/f5c787dd835c68b1d72c666370ba4b0ec64e90a9) list [ODC-By](https://opendatacommons.org/licenses/by/1-0/). Preserve that attribution and verify the scope for individual concept text and derived art. The card identifies synthetic references from [Qwen3-TTS VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) and dialogue from [MioTTS-1.7B](https://huggingface.co/Aratako/MioTTS-1.7B). Both model cards list Apache 2.0. Check upstream output terms and document the separate image source before creating training pairs. The design captions are automatically generated. Voice consistency across lines still needs verification.

## LAION 6K audit

The [LAION card](https://huggingface.co/datasets/laion/6k-diverse-reference-voices/blob/5c470e318465b90b69e28ebe4558e67c95e023ff/README.md) and [TTS-AGI upstream description](https://huggingface.co/datasets/TTS-AGI/moss-reference-voices-consolidated/blob/71184046ff5bf57b7f6425456f2c4886b7790ed5/README.md) distinguish five sources. A catalog ID does not guarantee a unique speaker.

| Source | Rows | Language as indexed | Training assessment |
|---|---:|---|---|
| char | 1,336 | All missing | Generated MOSS-VA-v2 clusters. Best candidate for further review |
| emolia | 3,000 | 2,994 English, one Japanese, five other or missing | Real performances. Hold pending recording-level permissions |
| refvoice | 956 | English | Mixed real and generated sources, opaque provenance. Hold |
| mediathek | 472 | German | Reinterpreted broadcast sources outside target languages. Exclude |
| anime | 300 | English | Upstream reports anime-derived cloning or reinterpretation. Exclude |

[LAION's license file](https://huggingface.co/datasets/laion/6k-diverse-reference-voices/blob/5c470e318465b90b69e28ebe4558e67c95e023ff/LICENSE) specifies CC BY 4.0 and credit to both LAION and TTS-AGI. The original card lists the same license but also describes the project as private research. Clarify that inconsistency and generator provenance before training. The [anime source](https://huggingface.co/datasets/joujiboi/japanese-anime-speech-v2) carries a different license label. We found no evidence of performer authorization for this project's synthetic reuse. The broad catalog license cannot settle those questions.

**Measured on the entire char subset.** All 1,336 originals decoded at 48 kHz mono. The 10th, 50th and 90th duration percentiles were 4.72, 6.32 and 12.11 seconds. The originals total 2.77 hours. None was shorter than 3 s, 216 were shorter than 5 s and one reached full scale after MP3 decoding. No exact PCM duplicates appeared within any variant. The original DNSMOS median was 3.337 from publisher scores. This estimates technical quality, with no direct evidence of casting fit.

Whisper small assigned English as the top language to 1,335 originals, including 1,330 at probability ≥0.90. The remaining low-confidence prediction was Arabic. Treat these as automatic estimates. There was no Thai or Japanese top prediction. The separate anime subset is also labeled English.

Each demo has an original, a denoised version and a converted version. Both processed variants decoded at 24 kHz. The publisher's preferred variant was original for 683 IDs, denoised for 325 and converted for 328. **These are three versions of the same line.** Never use them as independent reference and target utterances. The 1,336 IDs have just 567 distinct leading k-codes, 500 repeated. Group conservatively by prefix and check acoustic neighbors before a split. The prefix meaning is unverified. It cannot establish the number of independent voices.

## Existing face and speech pairs

**Anime video.** [TA2.0](https://huggingface.co/datasets/neosapience/TA2.0_animation_dataset/blob/d1e554cede78d0830349e1fbfb19f7e2a011460b/README.md) has 6,487 visual references and 30.265 hours of clips. We matched every metadata path to a video listing. There are 4,974 English clips and no Japanese or Thai clips. Of the reference IDs, 1,719 occur once and 3,586 span multiple languages. The visual ID provides no speaker mapping. The index lacks speaker IDs, transcripts and casting judgments. The authors screened visual consistency and artifacts. The median estimated SNR is 18.79 and 10,822 clips have horizontal padding. These come from metadata only. The release lists Apache 2.0 while [embedded audio retains separate attribution and CC BY or CC0 terms](https://huggingface.co/datasets/neosapience/TA2.0_animation_dataset/blob/d1e554cede78d0830349e1fbfb19f7e2a011460b/ATTRIBUTION.md). No per-speaker consent for voice synthesis was verified. At most, investigate visual preprocessing separately.

**Realistic video.** [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D/blob/1658cd342dff90010aa843eaeebd53610a08b1dc/README.md) has 7,442 exact WAV/video filename matches across 91 actors, with 76–82 pairs per actor. These are file listings. We did not decode participant media or evaluate synchronization. Twelve scripted sentences and emotional performances offer controlled comparisons, but the ratings concern emotion. The project lists [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) for the database and [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/) for individual contents. Review database attribution and share-alike conditions separately from performer consent for synthesis.

### Additional sources reviewed from publications and cards only

| Resource | Evidence and decision |
|---|---|
| [JAFS](https://pure.nitech.ac.jp/en/publications/jafs-construction-of-japanese-anime-face-and-speech-dataset-for-c-2/) | Closest published anime method. 111 female game speakers and 3,330 images paired by facial similarity. Potentially noisy alternatives. No downloadable training grant verified. Seek author terms before acquisition. |
| [Eversoul assets](https://huggingface.co/datasets/garnetrapture/evai-assets) | Actor IDs, portrait slots and 63,328 Korean/Japanese voice lines. The card limits use to research and noncommercial personal use and reserves underlying owners' rights. Exclude game assets. |
| [SpeakingFaces](https://issai.nu.edu.kz/download-speaking-faces/) | Synchronized real-person streams and artifact flags under CC BY 4.0. Ethics review of the original research does not establish consent for our multilingual synthesis use. Hold. |
| [VoxCeleb1](https://www.robots.ox.ac.uk/~vgg/data/voxceleb/vox1.html) | Official page specifies CC BY-SA 4.0 for metadata and reports audio and source links unavailable. Celebrity matching is a different objective. Exclude. |
| [LAION roleplay](https://huggingface.co/datasets/laion/emotional-roleplay-finetuning-dataset) | CC BY 4.0, 67,491 synthetic clips including 23,236 English. Captions and acting styles could inform delivery experiments. No matched artwork. |
| [AnimeVox](https://huggingface.co/datasets/RenderCode/AnimeVox) | Card states CC BY-NC 4.0. Only 19 existing characters across 11,020 English clips. No evidence of complete artwork and performance permissions. Exclude. |
| [Moe Speech](https://huggingface.co/datasets/litagin/moe-speech) | Custom data-analysis terms tied to Japanese copyright law, no redistribution. No project-specific synthesis authorization verified. Exclude. |
| [Thai TVSpeech](https://huggingface.co/datasets/typhoon-ai/TVSpeech) | CC BY audio sources, 570 utterances explicitly intended for ASR evaluation. Exclude from training. No verified character pairs. |

## M3.3 pilot proposal

Follow the [M3.2 generator review](../m3_2_generators/README.md) before preparing portraits.

1. **Check rights and quality first.** Build a private source register for 24 eligible adult synthetic Japanese personas. Retain the reference and at least two different, intelligible dialogue scripts per voice. Inspect peak warnings, listen for artifacts and check that same-persona clips sound more consistent than unrelated pairs. Replace failed roles. Limit repeat-heavy personas to equal contributions.
2. **Test both styles without confounding them with language.** Commission or generate an authorized anime and realistic view of each of those 24 original characters. Keep both views and variants in one family. Use only visual details for artwork and withhold the voice labels from the image artist. These 48 proposed images provide weak initial pairs.
3. **Validate casting separately.** Present plausible alternatives alongside the intended voice on matched lines under suitable permissions. Allow multiple good voices or none. Keep independent listener ratings separate from the prompt that produced the pair. Review quality and pronunciation separately.
4. **Decide whether to expand.** Use the 24-persona pilot for data feasibility. Create a separate, larger, family-disjoint retrieval experiment with a shuffled-pair control and the M2.9 baseline. Keep Thai and English evaluation separate until suitable data exists. Source original Thai-speaking synthetic or consenting performers and matched scripts, with both visual styles represented. LAION char remains a possible English retrieval pool after clarification. No conclusion about trilingual generalization follows from Japanese-only training.

The 24 roles proposed here are new. The previous M2 pilot remains evaluation-only. Keep restricted assets and manifests out of GitHub.
