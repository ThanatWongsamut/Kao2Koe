# M2.1 · Character reference inventory

**24 synthetic candidates collected, 0 cleared for the casting study.** This is a private collection and integrity check. The [inventory](inventory.json) reports counts only. We have no character–voice pairings, listener judgments or evidence of casting quality yet.

| Visual style | Thai | English | Japanese | Total |
|---|---:|---:|---:|---:|
| Anime | 4 | 4 | 4 | 12 |
| Realistic | 4 | 4 | 4 | 12 |
| **Planned auditions** | **8** | **8** | **8** | **24** |

Language schedules a future audition. It conveys no information about the character. We assigned slots separately from the prompts. Each cell includes briefs for two women and two men and spans three adult age bands (20–39, 40–59 and 60–79). These are design choices in a small exploratory set. They do not prescribe how a character should sound.

## What we collected

We used the built-in OpenAI image generation tool once per fictional character, from text alone. The exact model revision was unavailable. No source portraits, reference audio or MiniMax H3-Image material entered this set. Each brief called for a single adult facing the camera against a plain background with no text. The private manifest records the submitted prompt, generation ID, checksum, size, original view, character family, intended audition language and rights record.

All 24 original RGB PNGs measure 1,254 × 1,254. A visual check of the contact sheet found one visible face per portrait, clear eyes and mouth, and no visible captions. The collection uses one generator and similar framing throughout. It cannot establish generalization to other artists, real photographs, profiles, expression changes or multiple views.

## Integrity checks

The [offline checker](../../src/kao2koe/characters.py) validates the file inventory, SHA-256 checksums, decoded RGB pixels, unique families, six balanced cells and pending permissions. It found 24 distinct pixel arrays. We also compared all 276 pairs using a 64-bit difference hash. We averaged RGB values in an 8 × 9 grid and compared adjacent columns. The closest pair differed in 7 bits. No pair met the exploratory flag threshold of 5 bits or fewer. This simple check can miss repeated characters and flag similar poses. It cannot establish identity or provenance.

To rerun with the private archive, extract it locally outside version control. From the repository root, run the following commands with Python 3.12.

```sh
python -m pip install -e '.[portraits]'
python -m kao2koe.characters /path/to/Kao2Koe-M2.1
```

Compare the output with [inventory.json](inventory.json). The folder must contain `manifest.json` and `images/KNN.png` for each ID. The checker targets this specific pending collection and rejects changed approval states. It checks recorded declarations against the expected intake format. It cannot independently verify them. Without the private collection, run the [fixture tests](../../tests/test_characters.py) with the portraits extra installed.

```sh
python -m unittest discover -s tests -p test_characters.py
```

## Scope and next decision

The [data policy](../../docs/data-policy.md) requires separate evidence for each intended use. Keep the originals, gallery, prompts, identifiers and rights register private. The [generator terms](../../THIRD_PARTY_NOTICES.md#optional-image-generation) need review against the actual account agreement and proposed use. No approvals were inferred from generation. Feature extraction, listening, training, evaluation, external processing, commercial use and release are all on hold. If rights cannot be established, replace the affected slots with independently licensed or commissioned work. Keep this development collection separate from the 600-character study.

**M2.2** covers portrait and 設定資料 preprocessing. Test the single-view path and preserve missing views explicitly. A valid comparison of a portrait with a sheet needs separately cleared, matching views of the same character. Repeating one portrait in several panels would not test the value of extra information.
