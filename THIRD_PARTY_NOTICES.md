# Third-party notices

Kao2Koe’s [Apache 2.0 license](LICENSE) covers original project code and documentation. The [research plan](docs/research-plan.md) references the projects below. This repository distributes no third-party checkpoints or datasets. The M1.5–M1.7 Apple silicon implementation adapts the VoxCPM2 inference procedure.

These summaries help contributors choose appropriate inputs and dependencies. The upstream terms govern each artifact. Check the exact revision and delivery method before use or redistribution.

## M3.9 cross-style auditions

[The audition study](experiments/m3_9_auditions/README.md) uses the project’s Qwen-Image-2512 portraits, scripts and fictional adult briefs. It reuses the VoxCPM2 and MLX inference code, Whisper medium and small, SpeechBrain ECAPA-TDNN and FFmpeg described below. The public report contains aggregate results. No portraits, audio, weights, embedding files or individual ratings are distributed.

## M3.8 portrait pairs

[The casting pilot](experiments/m3_8_pairs/README.md) uses the M3.6 Qwen-Image-2512 release and the frozen Google SigLIP 2 vision encoder described below. The project supplied the fictional adult briefs. Portraits, embeddings, individual assessments and exported galleries remain private. This experiment produced no voice data.

## M3.7 anime prompts

[The anime comparison](experiments/m3_7_anime/README.md) reuses the pinned Qwen-Image-2512 checkpoint and software from M3.6. The project supplied the fictional briefs and prompt changes. The paired images and offline viewer exports remain private.

## M3.6 checkpoint comparison

[Qwen-Image-2512](https://huggingface.co/Qwen/Qwen-Image-2512/blob/25468b98e3276ca6700de15c6628e51b7de54a26/README.md) by the Qwen team declares [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) in its model card. The pinned snapshot has no separate LICENSE or NOTICE file. [M3.6](experiments/m3_6_checkpoint/README.md) compares it with the original release below using the same software and project-authored prompts. No weights, portraits or individual ratings are distributed. Generated content needs a separate rights review.

## M3.5 prompt comparisons

[The prompt study](experiments/m3_5_prompts/README.md) uses the same Qwen-Image release and generation software described below. The inputs were project-authored fictional descriptions. Analysis used Pillow and NumPy locally. Original and generated portraits, per-image ratings and viewer exports remain private.

## M3.3 and M3.4 portrait generation

[M3.4](experiments/m3_4_cast/README.md) reuses the checkpoint, software and evaluator from M3.3 with 24 project-authored fictional briefs. Only code, briefs and aggregate findings are public. No source images or recordings were used for generation.

The [portrait pilot](experiments/m3_3_portraits/README.md) runs [Qwen-Image by the Qwen team](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) directly on a Google Colab GPU using Hugging Face Diffusers, Transformers and Accelerate. The [pinned release license](https://huggingface.co/Qwen/Qwen-Image/blob/75e0b4be04f60ec59a75f475837eced720f823b6/LICENSE) is Apache 2.0. We use the frozen SigLIP 2 vision model below for local evaluation. No weights, generated portraits or voice pairings are distributed.

## M3.2 image generator assessment

The [license review](experiments/m3_2_generators/README.md) and [release register](experiments/m3_2_generators/releases.json) document candidate generators. Only public release metadata and terms were examined. No generator is bundled. The proposed [Qwen-Image release](https://huggingface.co/Qwen/Qwen-Image/blob/75e0b4be04f60ec59a75f475837eced720f823b6/LICENSE) lists Apache 2.0. If Cosmos outputs are used to train a future model, follow the attribution requirement in [NVIDIA §3.2](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).

## M3.1 source audit

The [audit](experiments/m3_1_datasets/README.md) publishes original aggregate analysis. Changes include grouping metadata, checking links and measuring selected audio locally. The [revision inventory](experiments/m3_1_datasets/REPRODUCE.md) identifies the exact sources. No raw data, transcripts or model weights are included.

- [LAION 6K Diverse Reference Voices](https://huggingface.co/datasets/laion/6k-diverse-reference-voices) by LAION, derived from [TTS-AGI/moss-reference-voices-consolidated](https://huggingface.co/datasets/TTS-AGI/moss-reference-voices-consolidated), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). OpenAI Whisper small was used for language estimates.
- [AItuber Persona Voices JA](https://huggingface.co/datasets/kizuna-intelligence/AItuber-Persona-Voices-JA) by Kizuna Intelligence, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The source database [AItuber-Personas-Japan](https://huggingface.co/datasets/DataPilot/AItuber-Personas-Japan) by DataPilot is available under [ODC-By](https://opendatacommons.org/licenses/by/1-0/).
- [TA2.0 Animation Dataset](https://huggingface.co/datasets/neosapience/TA2.0_animation_dataset) by Neosapience, Apache 2.0 with [separate audio credits](https://huggingface.co/datasets/neosapience/TA2.0_animation_dataset/blob/main/ATTRIBUTION.md). Only metadata and file listings were inspected.
- The [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) filename counts use the public Git tree. The database is available under [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) and the individual contents under [DbCL 1.0](https://opendatacommons.org/licenses/dbcl/1-0/).

## Core models

| Project | Proposed use | Upstream terms |
|---|---|---|
| [VoxCPM2 by OpenBMB](https://github.com/OpenBMB/VoxCPM) | M1.1–M1.7 speech experiments and [M2.4](experiments/m2_4_descriptions/README.md), [M2.5](experiments/m2_5_auditions/README.md), [M2.7](experiments/m2_7_presentation/README.md), [M2.8](experiments/m2_8_casting/README.md) and [M2.9](experiments/m2_9_adaptive/README.md) voice design. The [M2.5 runner](src/kao2koe/audition_mlx.py) adapts the batched inference code for text-only conditioning. The [M1.5 implementation](src/kao2koe/mlx_batch.py) changes execution to batched MLX inference with separate codec processing. | Apache 2.0 for the [code](https://github.com/OpenBMB/VoxCPM/blob/main/LICENSE) and [model weights](https://huggingface.co/openbmb/VoxCPM2) |
| [SigLIP 2 by Google](https://huggingface.co/google/siglip2-base-patch16-512) | [M2.3](experiments/m2_3_siglip/README.md) uses the frozen vision tower. The downloader repacks its tensor index locally and retains the original weight values. [M2.4](experiments/m2_4_descriptions/README.md) uses the same revision’s tokenizer and frozen text encoder to embed project-authored visual cues. | The [pinned Base/16 512 checkpoint](https://huggingface.co/google/siglip2-base-patch16-512/tree/a89f5c5093f902bf39d3cd4d81d2c09867f0724b) lists Apache 2.0 |

## Optional image generation

[M2.1](experiments/m2_1_characters/README.md) used OpenAI’s built-in image generation tool for private synthetic portrait intake. The exact model revision was unavailable. Check the applicable [Terms of Use](https://openai.com/policies/terms-of-use/) or [Services Agreement](https://openai.com/policies/services-agreement/), including restrictions on developing competing models, before any downstream use. The repository distributes no portraits and grants no license to them.

[MiniMax H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) has its own [Community License Agreement and Acceptable Use Policy](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/main/LICENSE). A creator can supply an original image or an independently prepared sheet without using this model.

- **Model improvement.** Section V.3 restricts using H3-Image, its outputs, or its results to improve other AI models. Its exception concerns H3-Image and its own model derivatives. Kao2Koe excludes H3-Image material from model development as described in the [data policy](docs/data-policy.md).
- **Territory.** Sections I and V exclude the European Union, United Kingdom, Republic of Korea, and United States from the standard grant. The restrictions also cover outputs and results.
- **Hosting and commercial use.** Section IV requires prior written authorization to provide a hosted service to third parties or when annualized revenue of the user or its affiliates exceeds USD 1 million. It also includes a commercial interface display requirement.
- **Distribution.** Sections III and V specify conditions for redistribution, notices, user terms, and safeguards. This page does not substitute for those obligations. Review the [platform terms](https://platform.minimax.io/protocol/terms-of-service) separately for API use.

## Research and evaluation tools

| Project | What to check |
|---|---|
| [OpenAI Whisper](https://github.com/openai/whisper) | M1.1, M1.3, M1.5–M1.7, M2.4–M2.5 and M2.7–M2.9 use the multilingual medium model. M1.6, M1.7, M2.4–M2.5 and M2.7–M2.9 also evaluate the recordings with multilingual small. The upstream project lists its code and weights under the [MIT license](https://github.com/openai/whisper/blob/main/LICENSE). |
| [MLX](https://github.com/ml-explore/mlx) and [MLX Whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) | M1.5–M1.7, M2.5 and M2.7–M2.9 run synthesis and transcription on Apple silicon with these MIT-licensed dependencies. The [transcription runner](src/kao2koe/speech_check.py) loads Whisper weights locally and uses fused encoder attention. |
| [Confucius4-TTS](https://github.com/netease-youdao/Confucius4-TTS) | The [repository license](https://github.com/netease-youdao/Confucius4-TTS/blob/main/LICENSE) is Apache 2.0. Check the separate checkpoints and supporting models before use. |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) | The model card distinguishes Apache 2.0 code from CC BY-NC pretrained weights. Keep the weights out of commercial use unless separately authorized. |
| [SpeechBrain ECAPA-TDNN](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb) | M1.4 through M1.7 and M2.5–M2.9 use the [pinned embedding checkpoint](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/tree/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286) locally. The model card lists Apache 2.0. We distribute no model weights. |
| [WavLM Base Plus SV](https://huggingface.co/microsoft/wavlm-base-plus-sv) | M1.2 through M1.7 and M2.6–M2.9 use this model locally for speaker evaluation. No weights are distributed. The model card points to [Microsoft’s UniSpeech license](https://github.com/microsoft/UniSpeech/blob/main/LICENSE), which states CC BY-SA 3.0. Review the exact artifact and any attribution and share-alike obligations before using it as a training signal. |
| [audEERING GmbH, wav2vec2-large-robust-24-ft-age-gender](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender/tree/bad2737f529168bc3d3fcd97edfaba9583c7d36d) | M2.8 and M2.9 use the frozen age regression head for local noncommercial research evaluation. The checkpoint has a separate [CC BY-NC-SA 4.0 license](https://huggingface.co/audeering/wav2vec2-large-robust-24-ft-age-gender/blob/bad2737f529168bc3d3fcd97edfaba9583c7d36d/LICENSE). The repository distributes no weights and uses no age predictions for training or selection. |
| [librosa](https://github.com/librosa/librosa) | M2.6–M2.9 use pYIN for local pitch analysis. The repository contains no bundled copy of the library. |
| Irodori Character Voice by p1atdev | The [SigLIP](https://huggingface.co/p1atdev/Irodori-TTS-500M-v2-Character-Voice-SigLIP) and [Tagger](https://huggingface.co/p1atdev/Irodori-TTS-500M-v2-Character-Voice-Tagger) variants list MIT. Review the underlying encoders and codec separately. |

The datasets and papers cited in the research plan are references. Their inclusion in the bibliography grants no permission to redistribute recordings, reproduce a particular voice, or use images for training.

## Before distributing a dependency

1. Record its source, revision, license, copyright holder, modifications, and included files. Check code, weights, data, and service terms independently.
2. Include the license text and required notices with the distribution. For Apache 2.0 material, follow [section 4](https://www.apache.org/licenses/LICENSE-2.0), including marking changed files and preserving applicable attribution and upstream NOTICE content.
3. Update this inventory and the release documentation. If rights remain unclear, leave the affected artifact out of the release.
