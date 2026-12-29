# M3.2 · Can generated portraits train Kao2Koe?

**Use the original local Qwen-Image release for the first two-style feasibility test.** It covers anime and photography with one generator. Its published Apache 2.0 terms contain no restriction on using the generated images to train a separate speech adapter. That conclusion is a reading of the terms. For a license that expressly addresses training on outputs, **NVIDIA Cosmos-Predict2-2B-Text2Image** is the clearest candidate, subject to attribution and component checks.

This review covers original fictional adult characters, local text-to-image inference and downstream image-to-voice learning. A generated portrait would be encoded by frozen SigLIP 2 and paired with independently approved voice data. The adapter would learn casting preferences. It would receive no image-generator weights, internal activations or supervision to imitate the generator. A model trained to reproduce image generation would need a different assessment.

**No portraits generated, no weights downloaded, no training pairs approved.** Style fit comes from publisher descriptions. There are no measured quality rankings. We reviewed public documents on 2026-12-29 UTC. This is a project licensing assessment, not a legal opinion.

[Release register](releases.json) · [Evidence checker](verify.py) · [Tests](../../tests/test_generator_review.py) · [Data policy](../../docs/data-policy.md) · [M3.1 voice audit](../m3_1_datasets/README.md)

## Decision table

| Local release | Proposed use | Output-training assessment |
|---|---|---|
| [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) | Both styles, primary | **Compatible by review.** Apache 2.0. No express output-training clause. |
| [Cosmos-Predict2-2B-Text2Image](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image) | Realistic candidate, anime quality unknown | **Expressly addressed.** NVIDIA §3.2 requires credit when outputs train another model. Verify gated components before use. |
| [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) | Realistic and stylized fallback | **Conditional.** CreativeML Open RAIL++-M permits compliant output use. Check Attachment A. |
| [Animagine XL 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0/tree/2b7c1b397761bf5bd3cc42e5b39ec99314a75a96) | Anime specialist | **Conditional.** Same SDXL terms. Use original characters and review resemblance. |
| [Anima](https://huggingface.co/circlestone-labs/Anima/tree/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101) | Anime specialist | **Conditional.** Broad output permission, separate model-use restrictions and Cosmos lineage. |
| [Illustrious XL early release v0](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0/tree/dca0dac303e6dc4b0c31d8001bc685b89b5d0204) | Illustration | **Hold.** Different signals in the license, base model and card. |
| [FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) and [FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | General portraits | **Hold.** Apache releases and separate BFL synthetic-data guidance need reconciliation. |
| [Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image/tree/04cc4abb7c5069926f75c9bfde9ef43d49423021) and [Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6) | Both styles and fast realism | **Hold as a precaution.** Apache tags, shared decoder with FLUX. No finding that BFL terms automatically transfer. |
| [MiniMax H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image/blob/8ced60068623def5b74b4d10558117cb61d6482d/LICENSE) | Existing creator option | **Excluded.** Section V.3 prohibits using outputs or results to improve other AI models outside its narrow exception. |

## Why the licenses differ

### Qwen-Image

The [official card](https://huggingface.co/Qwen/Qwen-Image/blob/75e0b4be04f60ec59a75f475837eced720f823b6/README.md) describes both styles. The [bundled license](https://huggingface.co/Qwen/Qwen-Image/blob/75e0b4be04f60ec59a75f475837eced720f823b6/LICENSE) matches the operative terms of [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). The appendix fills in Alibaba Cloud's copyright notice. Sections 2–4 address the work and derivative works. They impose no downstream model-training restriction on generated portraits. They also give no warranty of copyright ownership or clearance of third-party likenesses.

The [pipeline](https://huggingface.co/Qwen/Qwen-Image/blob/75e0b4be04f60ec59a75f475837eced720f823b6/model_index.json) uses Qwen2.5-VL and a Qwen image autoencoder. The [technical report, Figure 6 and VAE discussion](https://arxiv.org/html/2508.02324v1) describes the Wan-2.1 architecture and decoder tuning. The relevant [Qwen2.5-VL-7B](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and [Wan 2.1 release](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) also list Apache 2.0. Use the bundled pipeline. These references describe provenance and do not establish byte identity with upstream checkpoints.

### Cosmos and Anima

The [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/) (§§1.2, 2.4 and 3.2) distinguishes outputs from derivative models, disclaims NVIDIA ownership of outputs and specifically addresses using Cosmos outputs to train an AI model. When that use begins, include **Built on NVIDIA Cosmos** in a qualifying project document or interface. Keep safeguards intact, follow [NVIDIA's Trustworthy AI terms](https://www.nvidia.com/en-us/agreements/trustworthy-ai/terms/) and review updates. Model redistribution has additional obligations.

The [public gated card](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Text2Image) presents the April 30, 2025 agreement. We did not accept the gate. Section 4 preserves separate component terms. The [pipeline documentation](https://huggingface.co/docs/diffusers/api/pipelines/cosmos#diffusers.Cosmos2TextToImagePipeline) identifies a [T5 encoder](https://huggingface.co/google-t5/t5-11b) and Wan autoencoder architecture. Check the packaged tokenizer license and any additional notices after authorized access. The model targets physical-world generation. Its suitability for character illustrations is untested.

[CircleStone's license](https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/LICENSE.md) §2(e) permits broad output use, including commercial use, subject to its restrictions. The [card](https://huggingface.co/circlestone-labs/Anima/blob/1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101/README.md) distinguishes commercial image use from hosting the generator or embedding its weights in a paid product. Keep generation within the permitted scope, review the bundled components and carry the Cosmos attribution conservatively. Prefer the simpler Qwen route.

### SDXL and Animagine

The [SDXL license](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/462165984030d82259a11f4367a4eed129e94a7b/LICENSE.md) addresses synthetic training in its derivative definition. The relevant clause concerns transferring patterns so the other model performs similarly. Kao2Koe learns to cast a voice from a portrait and cannot reproduce SDXL's image generation. Our reading is that this workflow falls outside that imitation clause. The output provision still requires compliant subsequent use. Attachment A includes restrictions on harmful profiling and discrimination. Use fictional briefs, never infer a real person's identity or sensitive traits for decisions about them.

[Animagine 4.0](https://huggingface.co/cagliostrolab/animagine-xl-4.0/blob/2b7c1b397761bf5bd3cc42e5b39ec99314a75a96/README.md) declares SDXL as its base and adopts its terms unchanged. Its [decoder config](https://huggingface.co/cagliostrolab/animagine-xl-4.0/blob/2b7c1b397761bf5bd3cc42e5b39ec99314a75a96/vae/config.json) references the [MIT-labeled FP16 fix](https://huggingface.co/madebyollin/sdxl-vae-fp16-fix). Use the packaged components. Avoid named franchise characters, recognizable likenesses, signatures and logos. Review generator-family effects before comparing it with SDXL.

### Holds and exclusions

- **FLUX.** The [schnell card](https://huggingface.co/black-forest-labs/FLUX.1-schnell) and [klein 4B license](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B/blob/e7b7dc27f91deacad38e78976d1f2b499d76a294/LICENSE.md) identify Apache 2.0. BFL's [licensing FAQ](https://help.bfl.ai/articles/9272590838) and [synthetic data page](https://bfl.ai/use-cases/synthetic-data) separately say training on FLUX outputs requires a synthetic-data license. [Website terms](https://bfl.ai/legal/terms-of-service) restrict training and [developer terms](https://bfl.ai/legal/developer-terms-of-service) include training in their competition clause. These sources leave the self-hosted Apache case unclear. Seek written clarification for the exact release and acquisition route before relying on it.
- **Z-Image and Turbo.** The official cards list Apache 2.0. The [base](https://huggingface.co/Tongyi-MAI/Z-Image/blob/04cc4abb7c5069926f75c9bfde9ef43d49423021/vae/diffusion_pytorch_model.safetensors), [Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/blob/f332072aa78be7aecdf3ee76d5c247082da564a6/vae/diffusion_pytorch_model.safetensors) and [schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell/blob/169573f54945f633efbe126a40a5676b4228363c/vae/diffusion_pytorch_model.safetensors) public manifests report the same SHA-256 for the default VAE weights. This is evidence of a shared file only. We found no statement applying FLUX output restrictions to all Z-Image generations. The hold is a project choice pending clarification of this component.
- **Illustrious.** [FAIPL 1.0-SD](https://freedevproject.org/faipl-1.0-sd/) excludes output from its license coverage. The [release card](https://huggingface.co/OnomaAIResearch/Illustrious-xl-early-release-v0) also discusses research use and limits on monetizing closed derivatives. The [Kohaku base](https://huggingface.co/KBlueLeaf/kohaku-xl-beta5) lists CreativeML OpenRAIL-M. Resolve those layers before adoption.
- **H3-Image.** Keep outputs and derived features, votes and audition results outside the research pipeline under the existing [exclusion](../../docs/data-policy.md#separate-minimax-h3-image-from-research). The [API terms](https://platform.minimax.io/protocol/terms-of-service) also restrict model improvement. No previously generated H3 sheet should be used as input to another generator for this dataset.

## Proposed M3.3 pilot

1. Start with new, independently authorized fictional adult briefs. Assess rights to DataPilot concepts and AItuber audio separately. Never send them to an external service without the corresponding grant. This review covers no hosted API, third-party quantization, LoRA, prompt enhancer, refiner or alternate checkpoint.
2. Try the pinned Qwen pipeline on four original briefs in both styles, with three seeds per style, for 24 exploratory renders. Evaluate identity consistency, brief fidelity, visible artifacts and resemblance to existing people or characters. Use the same scene, framing and brief across styles. Exclude voice labels from visual prompts. If capacity is limited, compare the SDXL fallback on the same briefs under its conditions.
3. If suitable, expand to 24 eligible roles and 48 retained portraits in the [pilot proposal](../m3_1_datasets/README.md#m33-pilot-proposal). Include independent casting judgments. Keep every view, related persona, voice family and near duplicate in the same split. Do not treat a shared prompt as ground truth for compatibility.
4. Record model ID, exact revision, component files, inference route, terms and review date, brief and artwork provenance, seed, prompt, output hash, synthetic label, reviewer and allowed purposes privately. Review external publication of any images, dataset or trained weights separately. A permission to use images for training alone cannot clear other inputs.

**Capacity.** The standard Qwen component weights in this manifest total 57.70 GB. The SDXL base default totals 13.88 GB and Animagine 6.94 GB. These decimal file sizes exclude runtimes and overhead. They are not memory estimates. Plan storage before selecting hardware.

## Reproduce the evidence check

From the repository root, the first command lists the reviewed decisions offline. The second reads public Hugging Face metadata and small pinned documents using curl. No tokens, gate acceptance, model inference or weight downloads are required.

```sh
python experiments/m3_2_generators/verify.py
python experiments/m3_2_generators/verify.py --online
python -m unittest discover -s tests -p 'test_generator_review.py'
```

The review matched 17 public manifests and 49 documents across ten alternatives, H3-Image and six supporting releases. The register records revisions, declared licenses, access status, and where available, document and VAE digests. Weight hashes and byte counts are publisher metadata. The byte counter sums default safetensors in the main pipeline component folders and skips named FP16/BF16 variants. Different layouts can include more than one packaging of the same weights.

We did not accept gated terms. The public NVIDIA gate text is fingerprinted. The FLUX.1-schnell raw card requires access, so we used the rendered card and public release metadata. The checker cannot verify private terms, later policy changes, actual output rights or whether the selected hardware can run the generator. Recheck live documents and all separate components before generation. A match alone never approves a training asset.
