# M3.4 · Casting portraits for 24 fictional characters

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

For a completed run, copy and check all 48 panels locally. The CLI can also download completed ZIPs while rendering proceeds. The example uses a local Python environment with `pip install -e '.[vision]'`. Stop the runtime after verification or promptly on abandonment.

```sh
for brief in $(seq -w 1 24); do
  for style in anime realistic; do
    file="$brief-$style.zip"
    colab download -s kao34 "content/pilot34/$file" "runs/m3.4/$file" || exit 1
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
