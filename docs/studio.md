# Kao2Koe Studio · M7 engineering preview

Use a portrait, a character sheet (設定資料), or both to audition three synthetic voices. Save one, then read dialogue in Thai, English or Japanese. The interface runs on loopback for a single local operator.

**Release status.** This preview exercises the creator workflow with a fixed bank. The image adapter is still untrained. There are no Kao2Koe weights to release. No casting accuracy, identity guarantee or production readiness claim is made. The M1.7 final speech benchmark, data collection, adapter training, rights review and locked evaluation remain open.

## Try it

From the repository root in a Python 3.12 environment, install the dependencies and point the app at a complete [M1.3 bank](../experiments/m1_3_benchmark/README.md#reproduce-the-benchmark). The bank must have `design.json` plus the twelve voice directories with reference, Thai, English and Japanese recordings and their metadata. A reference-only folder lacks the matching audition lines.

```sh
python -m pip install -e '.[voxcpm,similarity,studio]'
kao2koe-studio --bank runs/m1.3 --store runs/studio --download
```

Use `--download` to allow missing pinned model assets to download. Leave it off for offline use. To make a fresh synthetic bank when none is present, run the following before starting Studio. Generation on CPU can take a long time. Listen to the references before rendering auditions.

```sh
python -m kao2koe.benchmark design --run runs/m1.3
python -m kao2koe.benchmark render --run runs/m1.3
```

1. Open [the local interface](http://127.0.0.1:7860). Supply artwork you can use. The server accepts uploads up to 12 MB. Keep each image within 24 megapixels.
2. Choose the audition language and click **Find three voices**. Compare the same prerecorded line in all three voices. Change the audition language and repeat to hear another language.
3. Choose a take, name the character and click **Save voice**. The app creates a new ID and a private copy of the original synthetic reference. Names can repeat.
4. Select the saved identity, enter one line in the chosen language and click **Generate speech**. Keep the line under 121 printable characters. Language is metadata. Text determines the spoken language. There is no translation step.
5. Reopen Studio with the same bank and storage folder to resume. The original reference stays fixed. Each new take gets a new WAV and JSON file. Stop the server with Ctrl+C.

The app keeps voice data, names and scripts on disk. Gradio handles uploads and previews in a temporary cache. Stop the app before removing a saved identity's folder. Keep the storage folder private. Use only a trusted local machine and a trusted synthetic bank. Avoid public tunnels, network exposure and shared deployments.

## Python API

```python
from PIL import Image
from kao2koe.studio import Studio

studio = Studio("runs/m1.3", "runs/studio")
with Image.open("portrait.png") as image:
    options = studio.cast(image)
for voice in options:
    print(voice, studio.audition(voice, "ja"))

# Replace the example choice with the voice approved by the creator.
voice_id = studio.save(options[0], "Aki")
reopened = Studio("runs/m1.3", "runs/studio")
assert voice_id in reopened.identities()
wav = reopened.speak(voice_id, "ja", "川の向こうに明かりがついたよ。", seed=42)
print(wav)
```

For a sheet alone use `studio.cast(None, sheet)`. For two images use `studio.cast(portrait, sheet)`. The Python API returns file paths for audio.

## Local inference API

With Studio running, the Gradio client can call four named endpoints. The initial cast returns a radio update, the script and three audio previews. The save response contains a dropdown update and the persistent ID.

```python
from gradio_client import Client, handle_file

client = Client("http://127.0.0.1:7860", verbose=False)
options, script, *previews = client.predict(
    handle_file("portrait.png"), None, "en", api_name="/cast"
)
print(options["choices"], script, previews)
_, key = client.predict(options["value"], "Aki", api_name="/save_voice")
print(client.predict(api_name="/list_voices"))
print(client.predict(key, "en", "The sun is rising.", 42, api_name="/speak"))
```

## How the preview works

- [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14/tree/8d052a0f05efbaefbc9e8786ba291cfdf93e5bff) scores 12 hand-written visual cues. Inputs are padded to squares, preserving sheet edges. Two views receive equal weight. Each cue maps to one synthetic reference in the M1.3 bank. The top three are creative suggestions. This mapping is unvalidated, and backgrounds and styling can influence it.
- The chosen voice always uses its saved reference WAV. The app checks bank hashes, stored lineage and the pinned VoxCPM2 settings. The CPU path uses guidance 2 and ten steps to generate one take at a specified seed. M1.6 multi-seed selection remains a separate benchmark. Review delivery and line endings before accepting output.
- Studio uses original creator-supplied input. It does not contact MiniMax or prepare new sheets. It does not infer a person's real voice. No user audio upload is offered.
- The [repository license](../LICENSE) applies to original project code. See the [third-party notices](../THIRD_PARTY_NOTICES.md) and [data policy](data-policy.md) before distributing any model or media.

## Verification

The local integration check used Python 3.12, Gradio 6.26.0, Transformers 5.16.1 and VoxCPM 2.0.3 with the M1.3 synthetic bank. A simple illustrated fixture exercised portrait-only, sheet-only and two-input paths. The same illustration was used for both views, so this checks wiring only. The first suggested voice was saved and reopened to render new dialogue.

| Language | Input | Audio duration |
|---|---|---:|
| Thai | อีกฝั่งของแม่น้ำเปิดไฟแล้ว | 2.24 s |
| English | The lights are on across the river. | 2.08 s |
| Japanese | 川の向こうに明かりがついたよ。 | 2.40 s |

Run `python -m unittest discover -s tests` for the offline unit suite. The Studio tests use stand-ins for the image ranker and speech generator. The integration checks require local media and checkpoints.
