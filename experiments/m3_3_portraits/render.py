"""Single GPU runner. Start in the same directory as pilot.py and weights.json."""
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time
import zipfile

os.environ['HF_HUB_OFFLINE'] = '1'
import torch
from diffusers import QwenImagePipeline
import pilot as p

ROOT = Path('/content/qwen33')
OUT = Path('/content/pilot33')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load():
    """Encode all prompts once, then free the text model before denoising."""
    dtype = torch.bfloat16
    pipe = QwenImagePipeline.from_pretrained(ROOT, transformer=None, vae=None,
                                            torch_dtype=dtype, local_files_only=True)
    pipe.to('cuda')
    embeddings = {}
    prompts = [job.get('negative', p.NEGATIVE) for job in p.jobs()]
    prompts.extend(job['prompt'] for job in p.jobs())
    for prompt in dict.fromkeys(prompts):
        seq, mask = pipe.encode_prompt(prompt=prompt, device='cuda')
        if mask is None:
            # The diffusers true-CFG switch needs both negative tensors.
            mask = torch.ones(seq.shape[:2], device=seq.device, dtype=torch.long)
        embeddings[prompt] = (seq, mask)
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    print('Encoded all prompts', flush=True)
    pipe = QwenImagePipeline.from_pretrained(ROOT, text_encoder=None, tokenizer=None,
                                            torch_dtype=dtype, local_files_only=True)
    pipe.set_progress_bar_config(disable=True)
    pipe.vae.enable_slicing()
    pipe.vae.to('cuda')
    free = torch.cuda.mem_get_info()[0] / 2**30
    if free > 44:
        pipe.transformer.to('cuda')
        cpu_blocks = 0
    else:
        from accelerate import dispatch_model
        model = pipe.transformer
        blocks = len(model.transformer_blocks)
        cpu_blocks = max(1, blocks - int((free - 5) / .64))
        if cpu_blocks >= blocks:
            raise RuntimeError('Insufficient GPU memory')
        placement = {name: 0 for name, _ in model.named_children() if name != 'transformer_blocks'}
        for i in range(blocks):
            placement[f'transformer_blocks.{i}'] = 0 if i < blocks-cpu_blocks else 'cpu'
        dispatch_model(model, device_map=placement, main_device=0)
    return pipe, embeddings, cpu_blocks


@torch.inference_mode()
def main(brief=None, start_panel=None):
    jobs = [job for job in p.jobs() if brief is None or job['brief'] == brief]
    if start_panel is not None:
        panels = [j['brief']+'-'+j['style'] for j in jobs[::3]]
        jobs = jobs[3*panels.index(start_panel):]
    if not jobs:
        raise ValueError('Unknown brief')
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError('Use a GPU supporting BF16')
    OUT.mkdir(exist_ok=True)
    weights = json.loads(Path('weights.json').read_text())
    if len(weights) != 14 or set(weights) != {str(f.relative_to(ROOT)) for f in ROOT.rglob('*.safetensors')}:
        raise ValueError('Unexpected component set')
    for i, (name, expected) in enumerate(weights.items(), 1):
        if digest(ROOT/name) != expected:
            raise ValueError('Incorrect weight shard ' + name)
        print('Verified', i, 'of 14', flush=True)
    pipe, embeddings, cpu_blocks = load()
    meta = dict(plan=p.fingerprint(p.plan()), gpu=torch.cuda.get_device_name(0), dtype='bfloat16',
                cpu_blocks=cpu_blocks, python=sys.version.split()[0], weights=digest(Path('weights.json')),
                packages={lib: importlib.metadata.version(lib)
                          for lib in ('torch', 'diffusers', 'transformers', 'accelerate', 'Pillow')})
    print(meta, flush=True)
    for start in range(0, len(jobs), 3):
        group = jobs[start:start+3]
        name = group[0]['brief'] + '-' + group[0]['style']
        target = OUT / (name + '.zip')
        if target.exists():
            continue
        seq, mask = embeddings[group[0]['prompt']]
        neg, nmask = embeddings[group[0].get('negative', p.NEGATIVE)]
        begin = time.monotonic()
        print('Rendering', name, flush=True)
        images = pipe(prompt_embeds=seq, prompt_embeds_mask=mask,
                      negative_prompt_embeds=neg, negative_prompt_embeds_mask=nmask,
                      width=p.WIDTH, height=p.HEIGHT, true_cfg_scale=p.CFG,
                      num_inference_steps=p.STEPS, num_images_per_prompt=len(group),
                      generator=[torch.Generator(device='cuda').manual_seed(job['seed']) for job in group]
                      ).images
        seconds = round(time.monotonic()-begin, 2)
        records = []
        with zipfile.ZipFile(target.with_suffix('.tmp'), 'w') as archive:
            for job, image in zip(group, images, strict=True):
                path = OUT / job['file']
                image.save(path)
                records.append(dict(file=job['file'], sha256=digest(path)))
                archive.write(path, path.name)
            archive.writestr('manifest.json', json.dumps(dict(meta, images=records, seconds=seconds)))
        target.with_suffix('.tmp').replace(target)
        print('Complete', name, seconds, 's', flush=True)
    print('Finished all', len(jobs), flush=True)


if __name__ == '__main__':
    main()
