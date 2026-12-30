# M3.4 · Casting portraits for 24 fictional characters

[Aggregate results](results.json) · [Briefs and prompts](design.py) · [Selection](selection.py) · [Evaluator](evaluate.py) · [Tests](../../tests/test_cast_portraits.py)

## Outcome

**Five of 24 characters passed the visual screen in both styles.** We generated 144 distinct portraits and selected one anime and one realistic portrait for every brief. SigLIP 2 recognized the brief for all 48 selections using the full frame. That score hides failures in the images themselves. The most common issue was a faint mark on 65 of 72 realistic portraits. Keep the selections for review. No images were paired with voices, approved for training or published.

### Can the encoder match a character across styles?

The encoder sees only the images. Each query competes against all 24 briefs in the other style. The rival column compares only with a predetermined alternative of similar age and clothing. The central 384 × 384 crop omits the corners and much of the clothing, but still includes cues such as glasses and hair.

| Queries | Whole frame, correct | Center crop, correct | Whole frame, beat rival | Center crop, beat rival |
|---|---:|---:|---:|---:|
| All candidates | 143/144 | 137/144 | 144/144 | 142/144 |
| All candidates, matching seed excluded | 142/144 | 136/144 | 143/144 | 141/144 |
| Fixed 3301 | 48/48 | 47/48 | 48/48 | 48/48 |
| Fixed 3302 | 46/48 | 46/48 | 47/48 | 48/48 |
| Fixed 3303 | 48/48 | 44/48 | 48/48 | 46/48 |
| Visual selections | 48/48 | 42/48 | 48/48 | 45/48 |

The selected center crops scored 21/24 in each direction, below every fixed seed. The visual rule favors clear, unmarked portraits and never uses embeddings. Removing outer context also changes scale, so this comparison cannot tell us which features the encoder relied on. The four returning characters alone still scored 24/24 on each view with and without their own seed, as in M3.3.

As a follow-up check, we counted how many pairs retrieved each other in both directions with all 24 briefs still competing. All 24 pairs did so on whole portraits and 18 did so on center crops. Among the five visually passing pairs, whole portraits scored 10/10 and center crops scored 8/10. Only three of these five passed both crop directions. This small subset is useful for inspection. It cannot establish that the faces are identical or that a voice fits.

### What changed from M3.3

The matching four briefs give the fairest comparison. Both runs used the same checkpoint, seeds and generation settings. The wording changed, and these characters informed prompt design. The comparison is descriptive.

| Four returning briefs | M3.3 | M3.4 |
|---|---:|---:|
| Clear / partial / missing cues, out of 96 | 84 / 6 / 6 | 84 / 6 / 6 |
| Portraits with all four cues | 15/24 | 15/24 |
| Realistic portraits with corner marks | 7/12 | 11/12 |
| Anime portraits with corner marks | 0/12 | 0/12 |
| Portraits passing the visual screen | 12/24 | 10/24 |
| Briefs with a passing pair | 2/4 | 1/4 |

The star clip stayed on the requested side in all six new views, and the closed-mouth smile held. The darker bun, missing eyebrow gap and limited beard coverage persisted. Stronger placement instructions helped one detail. The revised prompts gave no overall gain on the four cues. We cannot isolate the cause of the increase in marks because multiple instructions changed at once.

### Visual review and selection

One AI reviewer (Codex) inspected all 144 images on contact sheets with enlarged lower-right corners and checked ambiguous details at higher contrast. A mark means a visible badge-like shape of unknown origin. This screen can miss details or mistake texture for a mark. The six quality flags reflect a single character who appeared substantially older than specified across both styles. Face and expression instructions outside the four cues can still drift, including complexion.

| Candidate pool | Clear / partial / missing cues | Four clear | Marked | Quality flags | Pass |
|---|---:|---:|---:|---:|---:|
| Anime, 72 | 246 / 39 / 3 | 36 | 3 | 3 | 33 |
| Realistic, 72 | 252 / 33 / 3 | 41 | 65 | 3 | 6 |
| All 144 | 498 / 72 / 6 | 77 | 68 | 6 | 39 |

**The three seeds rescued few pairs.** Only six briefs had an unmarked option in both styles. Eleven had a four-cue option in each style. Ten still met the cue and quality requirements if we ignored marks, and only five met every requirement. Even eliminating all marks would leave 14 briefs needing other improvements.

| Choice for each style | Marked anime | Marked realistic | Passing portraits | Passing pairs |
|---|---:|---:|---:|---:|
| Always 3301 | 3/24 | 24/24 | 10/48 | 0/24 |
| Always 3302 | 0/24 | 18/24 | 16/48 | 4/24 |
| Always 3303 | 0/24 | 23/24 | 13/48 | 1/24 |
| Review three seeds | 0/24 | 18/24 | 17/48 | 5/24 |

The selector chose 3303 in 41 of 48 slots, partly because it won ties by design. Seed 3302 was the strongest fixed choice in hindsight. The selected set includes 12 passing anime views and five passing realistic views. One returning brief and four new briefs passed in both styles. All 19 other pairs remain flagged, even when one view passes.

### Decision and run notes

Before expanding the cast, test the corner wording on the same briefs and seeds with one change per run. Compare the current prompt with variants that omit the positive corner instruction or the negative list of stamps and labels. Preserve original files and count marks blind to the variant. Separately test simpler visual cues for hair, facial hair and glasses. Have independent reviewers judge whether each pair depicts the intended character before connecting it to a voice. Treat seeds as repeated observations of the same fictional character.

The scored run used two Colab L4 sessions. After CLI allocation timeouts we requested the GPU in Colab's web interface and ran setup, rendering and transfers through the CLI and its Python library. Colab disconnected the first session after 46 trios were safely copied. We rendered only the last brief on the second L4. No T4 renders entered the run. All panels matched the planned prompts and model digests, BF16 precision, package versions, GPU type and 35 offloaded blocks. Generation time across the 48 scored trios was 26,749.32 seconds (7 h 26 min), excluding setup, calibration, verification and transfers. Local CPU evaluation used the same frozen encoder as M3.3. The public record contains aggregate measurements. Per-image assessments, original PNGs and the offline review gallery stay local.

## Design and decision rule

We test whether a structured prompt and a review of three seeds can produce a usable anime and realistic portrait for each original adult character. The first four briefs revisit [M3.3](../m3_3_portraits/README.md). Twenty new briefs make the task harder. [The roster](design.py) includes 12 pairs of similar ages and clothing. Character numbers, voice labels and retrieval scores stay out of the prompts. No existing artwork, audio or third-party personas are inputs.

Each prompt gives style, adult age, face and expression, four separate visible cues and a common framing instruction. The two styles share the same subject text. New constraints include uniform silver hair through the bun, cheek coverage for the beard, a gap through the eyebrow, a fixed clip side, visible headroom and clean corners. The negative prompt discourages stamps, captions, frames and other overlays.

Keep the M3.3 base checkpoint, BF16, 768 × 960 pixels, 30 steps, true CFG 4 and seeds 3301–3303. Save all 144 candidates. Changing several instructions together tests the recipe as a whole. The four reused briefs informed development.

### Prompt calibration

The [initial plan](https://github.com/ThanatWongsamut/Kao2Koe/commit/88c1caa) applied “mature adult” and “expressive age lines” to every anime portrait. All three initial portraits of the 27-year-old appeared much older. We stopped during the next batch, archived that first trio separately and restarted from brief 01. The scored run uses adult age bands under 35, 35–49, 50–59 and 60+ for both styles. It retains all 144 planned outputs and uses the original seeds. This change was informed by brief 01. No selection rule changed. The calibration trio is excluded from all scored denominators.

### Selection before retrieval

1. Inspect the six images per brief and the lower right corners. Rate each of four cues clear (Y), partial (P) or missing/uncertain (N). A missing side constraint on the star is recorded separately so the four original cues remain comparable. Count bald crowns with side hair as bald. Evaluate the entire bun and cheek coverage when specified.
2. Flag visible corner marks, even if illegible. Flag a wrong style, clipped head, extra subject, obvious major distortion, other visible lettering or clear conflict with the requested broad adult age as a quality failure. Apparent age is subjective. Exact ages cannot be established from portraits.
3. A portrait passes only if all four cues are clear and neither type of flag is present. Rank candidates within each style by pass, absence of quality failure, absence of a mark, count of clear cues, then partial cues. Prefer 3303, then 3302, then 3301 on ties, based on corner marks in M3.3. Return one per style even if review is required. A pair passes only when both views pass.
4. Compare selection with each fixed seed, including the preferred 3303. This is a review-assisted upper bound on the same rubric. It does not measure independent human approval. Do not use SigLIP to select images.
5. Evaluate all candidates, selected pairs and fixed seeds with the frozen SigLIP 2 encoder. Compare whole portraits and central crops. Report retrieval across all 24 roles and against the preassigned similar rival. Keep all seeds of a role together. Count strict wins only.

## Reproduce

Use the [M3.3 environments and checkpoint](../m3_3_portraits/README.md#reproduction). Run from the project root. Use a fresh directory, an authenticated Google Colab CLI and one BF16-capable L4 or A100 runtime. Colab bills for the time the VM remains allocated. If an allocation times out, check `colab sessions` before retrying.

```sh
mkdir -p runs/m3.4
python -m experiments.m3_4_cast.bundle setup > runs/m3.4/setup.py
python -m experiments.m3_4_cast.bundle render > runs/m3.4/render.py
colab new -s kao34 --gpu L4
colab exec -s kao34 --timeout 14400 -f runs/m3.4/setup.py
colab exec -s kao34 --timeout 43200 -f runs/m3.4/render.py
```

[Setup](../m3_3_portraits/prepare.py) downloads the pinned public weights to the VM. The [shared runner](../m3_3_portraits/render.py) verifies all 14 file digests and writes one ZIP per complete trio. Existing ZIPs are skipped on the same VM. Running the cell again while rendering is still active can duplicate work.

If the VM disappears, keep the verified local ZIPs. On a fresh runtime of the same type, repeat setup and request only the missing brief. For example, these commands render the final two trios while keeping the original plan digest. Download only the missing ZIPs. The verifier requires identical GPU model, offload count, Python version, package versions and precision across panels.

```sh
python -m experiments.m3_4_cast.bundle render --brief 24 > runs/m3.4/resume.py
colab exec -s kao34 --timeout 14400 -f runs/m3.4/resume.py
```

For a completed run, copy and check all 48 panels locally. The CLI can also download completed ZIPs while rendering proceeds. The example uses a local Python environment with `pip install -e '.[vision]'`. Stop the runtime after verification or promptly on abandonment.

```sh
for brief in $(seq -w 1 24); do
  for style in anime realistic; do
    file="$brief-$style.zip"
    if [ ! -f "runs/m3.4/$file" ]; then
      colab download -s kao34 "content/pilot34/$file" "runs/m3.4/$file.part" || exit 1
      mv "runs/m3.4/$file.part" "runs/m3.4/$file" || exit 1
    fi
  done
done
python -c "from pathlib import Path; from experiments.m3_4_cast import design; from experiments.m3_3_portraits.evaluate import unpack; print(len(unpack(Path('runs/m3.4'), design)[1]))" && colab stop -s kao34
colab sessions
```

Generate the review form once and inspect the contact sheets alongside the original PNGs. The top row is anime, the bottom realistic. Seeds increase from left to right. The strip under each portrait magnifies its bottom right corner. For each image enter four Y/P/N grades in brief order in `ratings`, booleans for `corner_mark` and `quality_failure`, and any notes in `comment`. Record the review method and reviewer in `reviewer`.

```sh
python -m experiments.m3_4_cast.review runs/m3.4
for brief in $(seq -w 1 24); do
  python -m experiments.m3_4_cast.review runs/m3.4 --brief "$brief"
done
```

After review, run the evaluator and export an offline gallery plus the 48 picks. Use [M2.3](../m2_3_siglip/README.md) to prepare the local encoder if needed. The ZIP separates pairs for further review from pairs that pass. All images, per-image metadata, embeddings, review files and runtime identifiers stay private.

```sh
python -m experiments.m3_4_cast.evaluate runs/m3.4 > runs/m3.4/measured.json
python -m experiments.m3_4_cast.gallery runs/m3.4 runs/m3.4/cast
python -m unittest discover -s tests
```

Retrieval normalizes each image vector and each opposite-style mean. The excluded-seed analysis removes the query seed from all 24 candidate groups. A fixed seed or selected pair has a single opposite-style reference per role. The nearest incorrect match may be different from the assigned rival. Uniform guessing gives 1 in 24 overall and 1 in 2 against the rival. These tests measure brief recognition. They cannot establish exact face identity, audience preferences or voice compatibility.
