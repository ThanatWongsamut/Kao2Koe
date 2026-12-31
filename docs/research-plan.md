# Kao2Koe (顔から声へ)

*Designing multilingual voices from portraits and character sheets*

**Research plan v0.2 · MiniMax H3-Image and VoxCPM2 · Thai, English and Japanese**

A creator uploads an anime illustration, a realistic portrait or a character sheet (設定資料). Three voices audition with the same line. The creator saves one and can reopen it later to speak new dialogue in any of the three languages. For realistic portraits, the goal is an original voice the creator finds plausible.

**First decision.** Test whether VoxCPM2 can preserve a chosen voice across languages before paying for a large paired dataset. Then test whether a learned image adapter improves casting over a written voice description. The [M1.7 report](../experiments/m1_7_validation/README.md) closes the automated speech baseline on synthetic voices. The image adapter has not been trained. Collection targets, training settings and human listening thresholds remain proposals.

**M3.9 cross-style auditions.** [Three shared voices per character](../experiments/m3_9_auditions/README.md) produced seven matching AI favorites across 12 pairs. Keep the 36 recordings fixed for a separate human review. Flag recording defects independently of casting fit. Hold the Thai take with extra speech and review age cues for older roles. A later control should test how often the same voice wins for a different portrait of similar age. Keep these development ratings outside training.

**M3.8 paired portraits.** [The 24-character pilot](../experiments/m3_8_pairs/README.md) shortlisted 14 pairs. Review the 12 that also matched on center crops first, then inspect the two crop disagreements. Keep ten on hold. After human review and permissions checks, test whether listeners favor the same voice for both styles when presented separately. Use character-level splits to prevent leakage. This pilot supplies no training labels.

**M3.7 anime prompts.** [The side-by-side review](../experiments/m3_7_anime/README.md) covered every anime prompt and seed in M3.6. Use the revised TV anime direction on Qwen-Image-2512 in the next pilot. Verify hair length, hair markings, apparent age and expression against the brief. Keep the existing realistic prompt and review cross-style consistency before pairing any voices.

**M3.6 checkpoint comparison.** [The matched study](../experiments/m3_6_checkpoint/README.md) favors Qwen-Image-2512 for the next pilot. The reviewer found no lower-right marks in 186 portraits. Passes rose from 20 to 74, and from 50 to 74 when ignoring marks. Quality failures rose from 5 to 17. Test headroom and facial hair on new briefs and seeds. Repeat on matched hardware with independent reviewers before pairing portraits and voices.

**M3.5 controlled prompts.** [Matched comparisons](../experiments/m3_5_prompts/README.md) support retaining both corner instructions. A shorter photo description cleared two marks on one seed. Silver bun and white streak directions improved, but full passes across the attribute trials rose only from 3/48 to 4/48. Test these changes together on fresh seeds and briefs before scaling or assigning voices.

**M3.4 paired portraits.** [The expanded pilot](../experiments/m3_4_cast/README.md) generated 144 candidates for 24 fictional adults. Reviewing three seeds per style yielded five passing pairs, compared with four for the strongest fixed seed. The selected portraits matched their briefs in 48/48 whole-frame queries and 42/48 central crops. Only ten briefs could pass the remaining visual checks even if we ignored corner marks. Test corner wording and difficult visual cues separately, then seek independent judgments of character consistency. Keep these 24 development briefs separate from any final evaluation.

**M3.3 portrait pilot.** [Four fictional briefs](../experiments/m3_3_portraits/README.md) produced 24 portraits on a Colab L4. SigLIP 2 identified the brief across styles in 24/24 queries. Only two briefs had at least one portrait in each style with all four visible cues and no corner mark. Repeat the difficult cues and check pair consistency with independent reviewers before scaling. No voice was assigned and no adapter was trained.

**M3.2 generator review.** [The license assessment](../experiments/m3_2_generators/README.md) proposes the pinned local Qwen-Image pipeline for both styles. Recheck generator, concept, audio and output permissions separately. H3-Image stays in the optional creator workflow.

**M3.1 source audit.** [The measured inventory](../experiments/m3_1_datasets/README.md) prioritizes a new Japanese feasibility pilot before the larger collection. A subsequent casting study would connect 24 eligible synthetic AItuber roles to two original views per role, one anime and one realistic, then validate casting with listeners. Use LAION character demos only after resolving provenance and avoid counting processed variants as distinct utterances. Source Thai voices separately. The M2 materials have no training grant.

**Research status.** The separate human listening study needs 12 approved recordings and nine scripts. The proposed casting pilot needs 24 characters and 24 development voices. Approve the larger collection only after checking human agreement and whether a short learned sequence can carry a recognizable voice.

## 1 · Architecture and scope

| Component | Role in the first prototype | What gets updated |
|---|---|---|
| Qwen-Image and [Qwen-Image-2512](../experiments/m3_6_checkpoint/README.md) | Generate research portraits from original fictional briefs in [M3.3](../experiments/m3_3_portraits/README.md), [M3.4](../experiments/m3_4_cast/README.md) and [M3.5](../experiments/m3_5_prompts/README.md) | Nothing |
| MiniMax H3-Image | Prepare an optional consistent sheet for a creator who has only a single image, where terms permit | Nothing |
| SigLIP 2 Base, 512 px | Extract features independently from the original and individual views | Frozen |
| Voice design baseline | SigLIP 2 ranks written voice directions by their visual cues. VoxCPM2 reads a shared audition line | Nothing |
| Image-to-voice adapter | Translate visual features and a casting choice into a short sequence VoxCPM2 can read | Only this network and its small prediction heads |
| VoxCPM2 | Synthesize auditions, then reuse the approved WAV for dialogue | Frozen, including the audio encoder and decoder |
| Confucius4-TTS and OmniVoice | Compare cross-language transfer using identical reference clips | Evaluation only |

**Why VoxCPM2.** Its 30 languages include all three targets. It supports voice design, reference-based style control and continuation from a clip with a transcript. The developers report that cross-language behavior varies. Our tests decide whether its output is good enough. [Model card](https://huggingface.co/openbmb/VoxCPM2) · [Technical report](https://arxiv.org/pdf/2606.06928) · [Usage guide](https://voxcpm.readthedocs.io/en/latest/usage_guide.html)

### Two image paths

**Creator workflow.** Keep the original. If the creator supplies a usable sheet, use it directly. Otherwise, where permitted, ask [MiniMax H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) for a neutral close-up, three-quarter view, upper-body view and three expressions in a consistent grid. Preserve the style and proportions. Leave unknown details unspecified. Show the sheet for approval and allow the original alone if the model changed the design. Use explicit creator notes separately from image features.

**Research workflow.** Use independently commissioned or licensed sheets, portraits, sketches, photographs and alternate expressions with permission for model training. Create standardized sheets by cropping and arranging these assets. A missing view stays missing. New views from the same character belong to the same data split.

**Important constraint.** Section V.3 of the [H3-Image Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE) restricts using the model, its outputs or results to improve another AI model. The [MiniMax platform terms](https://platform.minimax.io/protocol/terms-of-service) also restrict model improvement. Unless separate rights explicitly allow it, keep H3 outputs and derived features, labels, auditions and ratings outside training, model selection and tuning. This separation is our conservative design choice. Keep the inference store separate and reject unknown provenance on dataset import.

For self-hosting, check sections I, IV and V before deployment. The community license excludes the US, UK, EU and Republic of Korea from its standard territory and requires prior written authorization for third-party hosted service or annualized revenue above the stated USD 1 million threshold. Check the applicable terms for the actual deployment. A creator-provided sheet or the original image keeps the rest of the system usable independently.

### Persist the voice after casting

Save a stable voice ID, the selected clean WAV, exact transcript, language, source permissions, model revision and generation settings. Keep an optional model-specific cache. Reuse the **same approved recording** for every new line via VoxCPM2 reference mode. Avoid feeding each generated line back into the next. Store speed, emotion and delivery separately. Keep the adapter prefix for reproducibility and compare it against the WAV after reloading.

This makes the image adapter responsible for the audition. The speech model handles later language changes. A new outfit or expression should never silently recast a saved character.

## 2 · The dataset we need

**The basic unit is a human casting judgment.** A useful record says that a particular voice fits a given character, includes a second utterance in that voice, and identifies alternatives listeners heard. A folder of unrelated portraits and recordings cannot teach this relationship on its own.

### Collect in stages

| Stage | Characters | Voice identities | Purpose |
|---|---:|---:|---|
| Speech screen | None | 12, four per reference language | Test six cross-language directions and three controls. Reserve these speakers for evaluation |
| Casting pilot | 24, half anime | 24, eight per language | Test the annotation procedure, audition quality and sheet value. Use for development only |
| First adapter dataset | 600, half anime | 300, 100 per primary language | Train and evaluate a small model only after the earlier tests work |

These are independent collection targets. Start small. The 600-character set is an experiment in sample efficiency, with no guarantee of production quality. Build nested training subsets of 60, 120, 240 and 480 characters to learn whether additional data still helps.

**For each character**, collect one original plus at least two independently sourced alternate views where possible. Aim for 1,800 views across 600 characters. Include some genuinely single-view cases. Keep the art style, source, creator notes and licensing metadata. Cover anime and realistic designs in every language group. Include similar-looking characters with different intended voices and counter-stereotypical casting. Hide names and voice instructions in the image-only test.

**For each voice**, aim for ten clean utterances averaging eight seconds, 3,000 clips or about 6 hours 40 minutes for 300 voices. Collect three neutral references, five different neutral target lines and two expressive lines. Start with natural pacing and clean single-speaker recordings without music, reverb, clipping or overlapping speech. Store original lossless masters and a mono 16 kHz training copy. Verify transcripts, names, numerals, silence and language by ear. Keep emotion and recording conditions labeled. Use separate source and target sentences.

**Voice identity is a performed role.** Track the underlying performer independently. One actor may provide several roles, but all their roles remain in one split. Recruit native Thai, English and Japanese speakers with explicit rights for model training, voice generation and intended deployment. A subset of bilingual speakers is valuable for comparing the same voice across languages. Do not require every actor to be trilingual or label synthesized translations as human recordings.

**Pilot recording brief.** For each of the 24 development voices, use the same ten-take format. This gives 240 clips or about 32 minutes of usable audio. Within each language, reserve one neutral reference sentence for auditions and two of the five other neutral lines for unseen-line checks. Record the remaining lines in varied lengths. On expressive takes, use the same character voice with a curious and then an urgent delivery. Capture a retake if the role, microphone distance or room changes audibly.

**M2.1 inventory.** The [first collection](../experiments/m2_1_characters/README.md) contains 24 private synthetic candidates with one original portrait each. At intake all downstream uses required separate approval. The private M2.5 verification covers the local audition workflow only. The commissioned casting pilot remains open.

**M2.2 preprocessing.** The [offline pipeline](../experiments/m2_2_preprocessing/README.md) accepts a portrait, a defined grid or individual panel boxes. It preserves all available crops and a missing-view mask. When a portrait accompanies six panels, the combined input keeps the portrait and the first five available panel roles. Sheet-only input retains all six. This provisional ordering keeps the encoder budget fixed. We verified geometry on test patterns.

**M2.3 visual features.** The [frozen SigLIP 2 extractor](../experiments/m2_3_siglip/README.md) saves one 768-dimensional pooled vector per selected view and a unit-length copy for cosine comparisons. The four M2.2 test cases yielded 16 vectors with reproducible CPU output. M2.5 subsequently used the same extractor on the 24 portraits. Human casting judgments remain open.

**M2.4 written baseline.** The [description experiment](../experiments/m2_4_descriptions/README.md) compares the selected views with two written visual cues per direction and keeps one option each from low, middle and high registers. The bank links visual cues to 12 original voice descriptions by hand. Chime led eight of ten geometric test cases. Before interpreting casting results, check for overuse of a few directions and compare against shuffled images.

**M2.5 private auditions.** [The audition run](../experiments/m2_5_auditions/README.md) produced 72 candidates from 216 takes for 24 approved synthetic portraits. Each character received three voice designs speaking the same sentence in one assigned language. This is separate from the six-way study with 24 independent development voices. Whisper small disagreed with every selected Thai transcript. Check the Thai wording by ear before collecting casting judgments. The later M2.6 check has separate permission for local evaluation.

**M2.6 private compatibility screen.** [The results](../experiments/m2_6_compatibility/README.md) compare all 72 clips with the written briefs and image-selected directions. Two speaker encoders found a stable presentation match for 17 of 24 characters across three candidates, versus seven at rank one. Nine characters had a candidate that also matched the requested relative register. Of 72 clips, 20 were flagged and 28 were uncertain. M2.7 compares optional presentation cues with these directions under matched conditions. The owner can override the target or leave it open. Independent listening, new generation and training remain separate decisions.

**M2.7 guided auditions.** [The paired comparison](../experiments/m2_7_presentation/README.md) reused the same 24 approved synthetic briefs, three directions, lines and seeds. With an explicit voice cue, the automated screen found a presentation match for 22 characters versus 17. It flagged two of 72 selected clips, with 25 uncertain. The fixed-seed comparison also flagged two. Keep the cue optional. Only six trios had confidently ordered registers, down from nine, and within-trio speaker similarity rose. Test whether varying timbre and register can recover distinct alternatives while preserving presentation. The separate listener preference study remains open.

**M2.8 feedback-informed auditions.** [The new comparison](../experiments/m2_8_casting/README.md) uses the owner's 72 previous paired choices, written age and acting directions to generate 216 new takes. The standard selector gave the best estimated age fit and 23 of 24 characters had a presentation-aligned option. The experimental selector matched more pitch and tempo requests, while only 21 characters retained an aligned option. Prefer the new prompts with standard selection for the next baseline. Review the experimental set against M2.7 with hidden labels before deciding whether its prosody tradeoff is worthwhile. Record age fit, personality, overall choice, reasons and trio variety separately. Older roles remain the clearest age gap. The development review does not replace the independent casting study.

**M2.9 adaptive pitch and age cues.** [The 24-character comparison](../experiments/m2_9_adaptive/README.md) replays the actual M2.8 review set. Revised prompts reduced estimated age error even with matched seeds. Adaptive selection recovered six more in-range clips than standard selection, with slightly worse age estimates. Older voices and tempo remain weak. Use the new side-specific review to test whether the English spectrum measurement predicts audible issues before relying on it.

### How to obtain usable pairings

1. **Build independent pools.** Commission original characters from artists, license creator-owned sheets or photograph consenting participants. For anime, seek partnerships with indie game and visual novel teams that can grant both artwork and performance rights. For realistic designs, include creator casting choices alongside any approved same-person samples. Keep these two label types distinct.
2. **Create comparable auditions.** Record shared neutral scripts within each language. For each character present six plausible voices speaking the same line in the same language. Mix close alternatives with a contrasting choice. Match loudness, randomize order, hide the source and avoid background clues. Use balanced assignments so each voice appears in many sets. Rotate the audition language across characters in each domain.
3. **Collect judgments.** Three independent native listeners each rate fit from 1 to 5, mark all acceptable voices and select a favorite or “none”. Collect recording quality and pronunciation separately. For the full set this gives 3,600 character–voice pairs, 1,800 six-way panels and 10,800 individual fit scores. Retain disagreements and rejection reasons.
4. **Create training examples.** Start with voices accepted by at least two of three raters. Resample the pool if none qualify. Seek two distinct accepted choices when genuinely available. Use rejected but plausible alternatives for ranking. Treat unheard candidates as unknown. Normalize acceptance votes across qualifying choices to make soft targets for the casting distribution. Never pair one take with itself as both reference and target.
5. **Control language shortcuts.** For a balanced subset of 60 characters, run two additional panels, one in each remaining language. That adds 120 candidate sets and 2,160 scores. Use the subset to detect whether Japanese becomes a shortcut for anime or whether reviewers prefer one language's recording conditions. This is separate from testing the same voice across languages.

**Pilot decision.** Before resampling, count how often at least two of the three listeners accept a common voice. As an initial rule, aim for 18 of 24 panels, including at least 8 of 12 in each visual domain. Review failures with creators. If listeners reject poor recordings, replace clips. If opinions divide between two strong choices, preserve both. If most panels lack any convincing voice, broaden the pool before scaling up. The full study has 12,960 planned fit scores including the extra language panels, before any repeats.

### Split before collecting votes

| Split | Characters | Anime / realistic | Voice IDs | Voices per primary language |
|---|---:|---:|---:|---:|
| Training | 480 | 240 / 240 | 240 | 80 |
| Validation | 60 | 30 / 30 | 30 | 10 |
| Locked test | 60 | 30 / 30 | 30 | 10 |

Assign character families, actors, voice families and near-duplicate artwork first. Draw candidates only from the same split. Reserve unseen artists or series where available and use held-out scripts for final listening tests. To avoid contamination, group synthetic variants by their source voice and record their generator. Track missing permissions and exclude expired or revoked assets and dependent rows. Audit for reused recordings and near-duplicates before each run.

### What public data can contribute

| Resource | Useful for | Limitation |
|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | Extra prompts across Thai, English and Japanese | Parallel texts do not establish a shared speaker |
| [Thai Common Voice research recipe](https://github.com/vistec-AI/commonvoice-th) | Investigating Thai pronunciation and ASR checks | An ASR corpus does not supply character casting or automatic permission to reproduce voices |
| [LibriTTS-R](https://www.openslr.org/141) | English clean-speech experiments | No image or casting labels |
| [JVS](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus) | Japanese shared-script and voice variation research | Separate commercial terms and redistribution limits |
| VoxCeleb and LRS3 | Historical references for real-person face and speech alignment | Access and rights require independent review. Matching a real speaker is a different task from fictional casting |

For measured character data, see the [M3.1 decision table](../experiments/m3_1_datasets/README.md). None of the speech corpora in this table is required to begin. Prioritize the commissioned pilot. VoxCPM2-designed synthetic voices can support a separately tagged, human-reviewed bootstrap experiment where rights permit. Keep the final evaluation anchored in independent characters and recordings. Compare natural-only training against mixed training to detect imitation of the baseline.

### Example data records

Illustrative IDs only. Store assets separately. Link approvals to scoped rights records, retain checksums and model versions, and keep performer contact information out of training manifests.

```json
{
  "character_id": "ch_0042",
  "family_id": "fam_017",
  "split": "train",
  "domain": "anime",
  "views": [
    {"asset": "art_42a", "role": "original", "source": "commission"},
    {"asset": "art_42b", "role": "neutral_face", "source": "commission"},
    {"asset": "art_42c", "role": "expression", "source": "commission"}
  ],
  "voice_id": "voice_019",
  "performer_group": "actor_011",
  "ref_clips": ["th_019_01", "th_019_02"],
  "target_clip": "th_019_06",
  "target_text": "วางกุญแจไว้บนโต๊ะข้างประตูแล้วนะ",
  "language": "th",
  "delivery": "neutral",
  "panel_id": "panel_0042_th",
  "fit_scores": [5, 4, 4],
  "accept_votes": 3,
  "rights_records": ["art_rights_42", "audio_rights_19"],
  "training_allowed": true
}
```

Store one row per listener and candidate in the underlying panel table with anonymous reviewer ID, presentation order, script ID, clip ID, fit, accept, favorite, quality and reason. Build the example above by joining those rows to the asset and rights tables. A boolean flag alone does not confer rights.

## 3 · Training the image-to-voice adapter

### Where the adapter connects

VoxCPM2 normally encodes the reference recording as a sequence of audio patches. Its feature encoder and projection map those patches into the language model's input space. The published checkpoint uses a hidden width of 2,048. During training, the projected features enter both the main and residual paths. The model computes diffusion and stop losses on masked target positions. [Checkpoint configuration](https://huggingface.co/openbmb/VoxCPM2/blob/main/config.json) · [Training and reference code](https://github.com/OpenBMB/VoxCPM/blob/main/src/voxcpm/model/voxcpm2.py#L277-L419) · [Inference code](https://github.com/OpenBMB/VoxCPM/blob/main/src/voxcpm/model/voxcpm2.py#L917-L985)

**Proposed modification.** Add a local wrapper around the training forward pass and the first inference pass. Supply learned vectors in the slots normally occupied by the projected reference features. This requires a code change. The stock WAV interface alone cannot accept these vectors. Pin the code commit, weights and tokenizer before implementation.

```text
original + available panel crops
        ↓
frozen SigLIP 2 → per-view features + view labels
        ↓
small attention network → plausible voice directions
        ↓                         ↑
32 learned queries + one selected direction
        ↓
32 × 2,048 projected reference vectors
        ↓
[reference start] [visual prefix] [reference end] [text] [audio start]
        ↓
frozen VoxCPM2 → audition WAV → creator picks one → saved identity
```

**Why a sequence?** Each vector is a learned conditioning input. It need not reproduce particular phonemes or align with a spoken recording. A picture cannot tell us which words a reference actor happened to read. Avoid a frame-by-frame regression target against an arbitrary recording.

### Architecture for the first run

| Block | Initial design | Reason |
|---|---|---|
| View encoder | Frozen [SigLIP 2 Base/16 512](https://huggingface.co/google/siglip2-base-patch16-512). Encode up to six views separately | Preserve face detail without shrinking a whole sheet into one image |
| View fusion | Project pooled features to width 256. Add a learned label for each view type and mask missing views. Drop auxiliary views at random on 25% of examples | Support portraits, full sheets and incomplete sheets |
| Casting head | A small classifier predicts probabilities over eight broad acoustic groups learned from approved training voices | Give one character more than one plausible vocal direction |
| Prefix generator | 32 learned queries, two cross-attention blocks, four heads, width 256, then normalization and a linear map to the checkpoint width | Start with a small trainable component. Compare 16, 32 and 64 slots only if needed |
| Auxiliary voice head | Project the pooled image and selected direction into the space of a frozen speaker encoder | Provide a low-cost identity signal before running the full speech model |

Fit the acoustic groups once on **training voices only**. Average normalized embeddings of several neutral recordings per performed role, then use spherical k-means. A candidate teacher is [WavLM Base Plus SV](https://huggingface.co/microsoft/wavlm-base-plus-sv) with 16 kHz inputs. First check same-role versus different-role rankings within each language and for bilingual actors. Inspect clusters for language, microphone and actor shortcuts. If groups mainly encode these factors, replace them with human-rated descriptors such as pitch range, vocal texture and brightness. Use listener judgments to verify perceived identity independently.

Each accepted pair supplies its broad direction during training. The casting head learns the vote-weighted distribution over accepted directions for that character. Add a learned vector for the selected direction to every prefix query. At audition time, sample plausible directions without replacement, generate in the same language and vary the seed. If few directions are plausible, vary the seed within them. Reject near-duplicates and permit fewer than three candidates when needed. Compare against three seeds from a single direction. The full reference voice ID and target recording never enter the visual branch.

**Worked example.** Suppose the six candidates receive 3, 2, 0, 1, 0 and 0 acceptance votes. The first two qualify. If they belong to different groups, assign their groups 60% and 40% of the casting target. If they share a group, combine their votes and retain both as valid speech targets. The one-vote candidate is ambiguous. Use the zero-vote candidates for explicit comparisons after excluding obvious recording failures. These labels describe the six options the panel heard. Rotate which voices appear together so the network cannot simply memorize popular choices.

### Training sequence

**A · Prove the speech interface first.** Pass actual projected reference features through the new wrapper unchanged. With fixed seeds and numerical settings, compare its outputs with the original model. Then optimize a separate free prefix for each of eight training voices using several lines and test on unused lines. Compare its voice similarity and intelligibility with true reference mode. For a screening check, aim for at least 75% correct matches and within ten percentage points of the real-reference score on unused lines. If this fails, inspect masking, length and training/inference parity before training the image adapter. This test isolates whether a short prefix can carry a voice at all.

**B · Learn casting from ratings.** Cache frozen visual features and speech embeddings. Train view fusion, the casting classifier and the auxiliary voice head. For each character, predict the distribution of accepted directions using soft cross-entropy over the acoustic groups represented in that panel, masking groups seen only in ambiguous examples. Within a direction, align the predicted voice vector to accepted voice centroids using cosine distance. For explicitly rejected candidates in the same panel, add a pairwise ranking loss. Count every accepted alternative as valid. Unrated and ambiguous examples do not become negatives. Validate against shuffled images and a popularity-only ranking. If the image adds no signal, inspect the panels and labels before using a GPU for speech training.

**C · Train the prefix through VoxCPM2.** Initialize the learned queries, prefix generator and output projection. Begin with the casting network frozen, then unfreeze view fusion at a lower learning rate. Provide the accepted direction, target text and a different utterance from the approved voice as the supervised speech target. Use neutral speech first. Balance batches by character, domain and language. Sample one target line per pair per visit. Add expressive examples with explicit style instructions only after neutral speech works.

- In both training and inference, substitute only the interior reference positions immediately after `enc_to_lm_proj` and before the combined input and residual path. Preserve the reference delimiters, text, audio-start marker, normal autoregressive target features and masks. Track the prefix positions separately from the general audio mask.
- Use a loss mask of zero on the reference, text and padding. Retain native target speech and stop labels. Keep target input history causal. The adapter may see only visual inputs and the selected direction. The answer recording must never appear in a reference slot.
- Freeze all VoxCPM2 parameters. Allow gradients through the frozen speech network into the prefix. Wrapping this pass in `no_grad` would disconnect the adapter. Cache only frozen inputs independent of the learned prefix.
- Check nonzero adapter gradients, unchanged base weights, finite prefix norms and correct stopping. Use free-running validation audio because teacher-forced loss alone can hide a model that ignores the image.

**D · Compare with the simpler system.** Compare the learned prefix to the vision-language description → VoxCPM2 baseline, using the same characters, scripts, number of candidates and listener protocol. If the description baseline wins, keep it for the product. If good candidates exist but are poorly ordered, train a separate ranking model on the approved comparisons before enlarging the generator.

### Starting objective and run settings

The base configuration uses equal weights for diffusion and stopping. [Official training configuration](https://github.com/OpenBMB/VoxCPM/blob/main/conf/voxcpm_v2/voxcpm_finetune_all.yaml) · [Fine-tuning guide](https://voxcpm.readthedocs.io/en/latest/finetuning/finetune.html)

```text
A free-prefix test     L = L_diff + L_stop
B casting warm-up      L = L_group + 0.5 L_cosine + 0.2 L_rank
C joint training       L = L_diff + L_stop + 0.1 L_casting
```

Here L_casting is the stage B objective. L_rank is the mean softplus of the rejected score minus the accepted score, comparing candidates for the same image using the same predicted representation. Omit it when no valid negative exists. Monitor individual losses and gradient scales. The extra weights are initial hypotheses.

| Parameter | Starting value |
|---|---|
| Optimizer | AdamW, weight decay 0.01, gradient clipping at 1.0 |
| Warm-up stage | Learning rate 3e-4, batch of 32 characters, at most 30 epochs |
| Speech stage | Learning rate 1e-4 for new prefix layers and 1e-5 for unfrozen casting layers. Use 5% warm-up, then cosine decay |
| Memory | Start with one or two examples per device, accumulate to 16 effective examples. Use BF16 where supported and activation checkpointing if needed |
| Checkpoint selection | Validate each epoch, render a fixed development panel and stop after three validations without improvement. Cap the first speech run at 15 epochs |
| Reproducibility | Save split hashes, base revisions, cluster centers, adapter weights, settings, seeds, throughput and peak memory. Repeat finalists with three seeds |

First profile 100 training steps on the available hardware before estimating cost. If memory is tight, shorten targets or reduce the microbatch before changing the model. Keep VoxCPM2 frozen during the first study. Consider LoRA only if the short-prefix interface works, clean data is sufficient and the remaining limitation is traced to the speech model.

### Diagnostic tests and decisions

| Test | What failure suggests | Action |
|---|---|---|
| Real reference vs free prefix on unseen lines | Conditioning capacity or masking problem | Fix parity, then try longer prefixes |
| Same direction, shuffled character images | The model is ignoring the artwork | Revisit pairings and scene shortcuts. Compare the casting head alone |
| Single portrait vs original plus authorized sheet | Extra views add little or introduce drift | Keep single-image support and reduce the view count |
| Three directions vs one direction with three seeds | Direction labels add little creative diversity | Simplify the head or revise acoustic groups |
| Direct prefix vs saved WAV after reload | Identity shifts at the persistence step | Compare reference and continuation modes, retain the approved original |
| Neutral vs emotional lines | Performance changes the perceived speaker | Separate performance labels and add matched recordings |

## 4 · Evaluation protocol

### Can listeners recognize the same speaker?

**Pilot evidence.** [M1.3](../experiments/m1_3_benchmark/README.md) tested the neutral line in all nine directions with 12 synthetic voices. A speaker encoder retrieved the intended voice from 12 references in 13 of 24 cross-language trials. [M1.4](../experiments/m1_4_encoders/README.md) found that ECAPA-TDNN retrieved the intended reference on all 24 of those same cross-language trials. Prioritize English → Thai, where the encoders disagreed on every output, and include matched examples where both agreed. The listener results table remains open because this automated task has different candidates and scoring.

**Robustness.** [M1.5](../experiments/m1_5_robustness/README.md) expanded the same 12 voices to five sentences per language and three seeds. Across 360 cross-language takes ECAPA-TDNN retrieved the intended voice 351 times and WavLM 238 times. Use ECAPA as the primary retrieval diagnostic for this panel and retain WavLM for disagreement analysis. Have native speakers evaluate wording and pronunciation separately from identity. Include the Thai keys line, Japanese meeting time, short train warnings and cases where both encoders succeeded despite a transcript mismatch.

**Pronunciation and selection.** [M1.6](../experiments/m1_6_pronunciation/README.md) compared text alternatives and automatic selection across 972 synthetic takes. Use the three-seed selector as the next baseline, keeping all decisions available for review. Test digit formatting for Japanese times on unseen lines. For Thai, ask native listeners to transcribe short clips without seeing the script first, then rate target words, tones and pauses. Include both ASR disagreements and clips where the recognizers agreed. Evaluate voice identity separately.

**M1 closeout.** [M1.7](../experiments/m1_7_validation/README.md) freezes a reproducible baseline for casting research. Reuse one approved WAV, produce three takes with fixed seeds, use ECAPA and Whisper medium to rank them and retain small and WavLM as separate checks. Review names, numbers, short lines and endings by ear. Keep the initial panel separate from casting development and locked evaluation. This closes the automated research milestone. Human identification, native-language pronunciation, naturalness and a second-generator comparison remain separate studies.

### Planned human listening study

1. Collect 12 clean, authorized reference clips from distinct speakers, four per source language. Start with 8–10 seconds of neutral speech each, with exact transcripts. Include similar-sounding speakers for a challenging comparison.
2. Start with VoxCPM2 in reference mode and [Confucius4-TTS](https://github.com/netease-youdao/Confucius4-TTS). Supply identical reference recordings and scripts. Keep [OmniVoice](https://github.com/k2-fsa/OmniVoice) as a third comparison if the first two disagree or miss the targets. Report whether a mode uses transcripts and keep generated references separate from human ones.
3. Write three lines in each target language, including a neutral line, a question and a pronunciation challenge. Ask native speakers to review them. Render 12 voices × 3 target languages × 3 lines × 2 models = **216 clips**. Adding OmniVoice brings the total to 324. Count repeats after reload separately.
4. For each trial play the original reference, then two versions of the same new sentence in the target language. One uses the intended voice and one uses a similar distractor from the same source-language group. Randomize order, match loudness and hide model labels. Ask which version sounds more like the reference. Rate naturalness separately.
5. Report results for all nine source-to-target combinations. Keep the three same-language controls visible. Record dropped words, pronunciation errors, accent carryover, speed, compute cost and generation time.

**Proposed pilot targets.** Aim for at least 75% correct choices in each cross-language direction, mean naturalness of at least 4/5 per target language, and no recurring meaning-changing errors. Start with five independent judgments per trial. Inspect uncertainty by speaker and expand borderline cases before committing to a model. Four source voices per language make this a screening test.

| Target | What native listeners check |
|---|---|
| Thai | Lexical tones, vowel length, numbers, names and sentence-final particles |
| English | Word stress, reduced vowels, names and question intonation |
| Japanese | Kanji readings, pitch accent, long vowels, doubled consonants and register |

### Draft listening materials

Use these as starting points for native review. The neutral line allows a fair voice comparison. The last line deliberately tests different language-specific details.

| Purpose | Thai | English | Japanese |
|---|---|---|---|
| Neutral | วางกุญแจไว้บนโต๊ะข้างประตูแล้วนะ | I left the keys on the table by the door. | 鍵はドアのそばのテーブルに置いておいたよ。 |
| Question | ฝนหยุดแล้ว ไปเดินเล่นกันไหม | The rain stopped. Want to go for a walk? | 雨がやんだね。散歩に行かない？ |
| Pronunciation | พรุ่งนี้เก้าโมงเช้า ช่วยซื้อข้าวกับไข่ให้หน่อยนะ | Could you record the meeting and keep a record of the votes? | 明日は四月一日です。午前八時に切符を買いに行きます。 |

For each model, fill each cell with the percentage of correct speaker matches, the mean naturalness rating and the number of judgments. Review the diagonal first to establish the same-language baseline.

| Reference language ↓ / Spoken language → | Thai | English | Japanese |
|---|---|---|---|
| Thai | Same-language control | Pending | Pending |
| English | Pending | Same-language control | Pending |
| Japanese | Pending | Pending | Same-language control |

If one direction fails, try a cleaner or longer reference and compare the same speaker in another reference language when available. If failures persist, assess a language-specific renderer using the same reference and the same tests. Keep the failing direction visible in the results.

### Does the image improve casting?

1. For the 24-character pilot use only independently cleared artwork. Compare the original, the sheet alone and both together. In a separate comparison show or hide the creator’s notes. Keep independently commissioned sheets distinct from H3-Image outputs, which stay out of the research dataset.
2. Compare a shuffled voice, description-driven VoxCPM2 and, once trained, our image adapter. Include Irodori as an optional Japanese anime comparison. Reuse the same neutral audition line and number of candidates. Have listeners judge every method against the same original artwork, without seeing the input variant used.
3. Have creators choose a favorite from three auditions. Have independent listeners compare the selected voice with a plausible alternative on a new line. Hide which system produced each voice. Record how often creators reject all three.
4. Repeat the chosen identity across Thai, English and Japanese. Compare voice fit separately for each visual domain and language. Recheck the identity test with the generated voices, since clean human references may have been easier to reproduce.

**Proposed pilot target.** Aim for a 65% preference over the matched control in each visual domain. Look for a repeatable improvement from full sheets before adding specialized processing. If the apparent improvement disappears when notes are hidden, prioritize reading the notes.

### When to adopt the learned adapter

On the locked test, compare the learned adapter directly with description-driven VoxCPM2. Ask listeners to choose the better fit on new dialogue. Allow ties, count them as half a win and report them separately. Treat a preference of 55% or higher in each visual domain with a 95% interval above 50% as evidence worth adopting, provided each language still clears the identity and naturalness targets. Report rejection rates and distinct usable voices per set, alongside latency and cost per approved voice. Use a bootstrap over characters for casting and over speakers for identity. If a small sample leaves the comparison uncertain, collect more independent characters or speakers before claiming a win.

## 5 · Execution order

| Order | Deliverable | Decision |
|---|---|---|
| 1 | Rights inventory, independent scripts and 12 reference voices | Confirm the source material covers the planned uses |
| 2 | 216 clips and two nine-cell listening tables | Identify weak language directions before collecting paired data |
| 3 | 24-character pilot, 24 voices and 432 individual fit scores | Check whether reviewers agree enough to learn casting preferences |
| 4 | Unchanged-reference parity test and eight free prefixes on development voices | Confirm the proposed interface works on new lines |
| 5 | Split manifest for the 600-character study and first 60 training characters | Fit the ranking baseline and inspect learning curves as collection grows |
| 6 | Frozen-base adapter, ablations and a locked evaluation | Choose the simplest system that meets casting and speech targets |
| 7 | Creator workflow with approved sheets, reusable WAVs and optional H3-Image conversion where permitted | Verify save, reload, new dialogue and the single-image fallback |

Keep the 24 development characters and the initial speech screen separate from the locked study. Use early validation for decisions and open the final test only after the model, scripts and thresholds are fixed.

## Appendix · Lessons from the four reference systems

### Face-TTS · Learn a relationship between faces and voices

The authors first train a pair of networks to associate the face and speech of the same person. A face representation then guides timing and speech generation in a diffusion model. During training, a fixed audio network compares features of generated and recorded speech to encourage speaker similarity. A vocoder converts the resulting spectrogram into sound. [Paper, §§3–4](https://arxiv.org/pdf/2302.13700) · [Audio examples](https://facetts.github.io/)

**Data.** VoxCeleb2 supplies 5,994 speakers for the initial face–voice model. The filtered LRS3 training set has 14,114 utterances from 2,007 speakers. The authors also use 448 LJSpeech test texts to check unfamiliar content. [Experimental settings](https://arxiv.org/pdf/2302.13700#page=3)

**Decision.** Use face crops as a baseline for realistic inputs. Evaluate how plausible the voice sounds for the character. A portrait cannot establish the real person's actual voice.

### Face-StyleSpeech · Separate speaker identity from delivery

First train a speech model that can take a recording as a speaker reference. Then teach a face encoder to predict that model's speaker representation. The authors use distance and contrastive objectives to align matching faces and voices while keeping speakers distinct. A separate model supplies prosody, the rhythm and intonation of a line. [Paper, §§2–3](https://arxiv.org/pdf/2311.05844)

**Data.** The authors report 245 hours and 553 speakers for their LibriTTS-R English speech setup, naming the clean-100 and clean-360 subsets. They train the face encoder on VoxCeleb with 1,251 identities and evaluate on 20 unseen VoxCeleb2 faces. These are the study's reported figures. The full LibriTTS-R collection is larger. [Experimental setup](https://arxiv.org/pdf/2311.05844#page=3) · [OpenSLR corpus description](https://www.openslr.org/141)

**Decision.** Save the chosen speaker separately from each line's language, speed and emotion. Test whether changing a character's expression accidentally changes their voice.

### Revival with Voice · Audition multiple voices and reuse a favorite

The authors align face and audio representations in a shared space. When training on video, the speech generator receives a face representation. When training on clean audio, it receives an audio representation. A separate description controls delivery and recording conditions. The system samples several plausible voices and can condition later lines on a generated sample. [Paper, §§2–3](https://arxiv.org/pdf/2505.18972)

**Data.** The authors describe more than 400 hours in LRS3, about 1,300 hours of English VoxCeleb2 clips with machine-generated transcripts, and 585 hours of LibriTTS-R. They sometimes stylize, blur or grayscale faces during training. Testing includes LRS3 and 20 artistic portraits. Those portraits provide limited evidence about anime sheets. [Data and evaluation](https://arxiv.org/pdf/2505.18972#page=3)

**Decision.** Use an approved sample as a reusable reference. Do a separate anime evaluation. The paper's consistency result does not establish performance across our three languages.

### Irodori Character Voice · Connect illustration features to Japanese speech

The researchers replace Irodori-TTS v2's reference speech branch with an image encoder and a small neural network. Only that network is trained. Two variants use WD Tagger ViT v3 or SigLIP 2. They feed visual features into a pretrained Japanese speech generator. [Method and listening examples](https://character-voice-control.p1atdev.workers.dev/) · [Code and checkpoints](https://github.com/p1atdev/Irodori-Character-Voice)

**Data.** The v2 base model developer reports about 50,000 hours of Japanese speech. I could not verify the source, size or pairing method of the separate character-image training set in the public project materials. The project identifies generated fictional characters in its demonstration. Those examples do not identify its training corpus. [Base model developer's response](https://huggingface.co/Aratako/Irodori-TTS-500M-v2/discussions/3) · [Character model card](https://huggingface.co/p1atdev/Irodori-TTS-500M-v2-Character-Voice-SigLIP)

**Decision.** Include the released models as optional Japanese audition baselines. Measure the quality of their direct Japanese output and the identity retained after passing the chosen sample through a multilingual model.
