"""Verify public M3.2 release evidence. No weights, credentials or remote code."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

REGISTER = Path(__file__).with_name('releases.json')
VAE = 'vae/diffusion_pytorch_model.safetensors'
COMPONENTS = ('text_encoder', 'text_encoder_2', 'unet', 'transformer', 'vae')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def snapshot(meta):
    """Capture the upstream declaration and public LFS inventory, without assuming permission."""
    card = meta['cardData']
    files = {x['rfilename']: x for x in meta['siblings']}
    primary = [x for path, x in files.items() if path.split('/')[0] in COMPONENTS
               and path.endswith('.safetensors') and '.fp16.' not in path and '.bf16.' not in path]
    result = dict(revision=meta['sha'], license=card.get('license_name') or card.get('license'),
                  gated=meta['gated'])
    if primary:
        result['component_bytes'] = sum(x['size'] for x in primary)
    if VAE in files:
        result['vae_sha256'] = files[VAE]['lfs']['sha256']
    if card.get('extra_gated_prompt'):
        result['access_text_sha256'] = sha256(card['extra_gated_prompt'].encode()).hexdigest()
    return result


def verify(model, entry, fetch):
    rev = entry['revision']
    require(re.fullmatch(r'[\w.-]+/[\w.-]+', model) and re.fullmatch('[0-9a-f]{40}', rev),
            'expected a pinned release')
    metadata = json.loads(fetch(f'https://huggingface.co/api/models/{model}/revision/{rev}?blobs=true'))
    expected = {k: v for k, v in entry.items() if k not in ('review', 'documents')}
    require(metadata['id'] == model and snapshot(metadata) == expected, f'{model} metadata changed')
    for name, digest in entry['documents'].items():
        require(name in ('README.md', 'LICENSE', 'LICENSE.md', 'LICENSE.txt', 'model_index.json',
                         'vae/config.json', 'text_encoder/config.json'), 'unexpected document')
        content = fetch(f'https://huggingface.co/{model}/raw/{rev}/{name}')
        require(sha256(content).hexdigest() == digest, f'{model} {name} changed')
    return len(entry['documents'])


def public_file(url):
    return subprocess.check_output(['curl', '-q', '-fsSL', '--proto', '=https',
                                    '--max-filesize', '1500000', '--max-time', '40',
                                    '--retry', '2', url])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--online', action='store_true', help='recheck pinned public HF documents')
    args = parser.parse_args()
    entries = json.loads(REGISTER.read_text())
    for model, row in entries.items():
        print(model, row['revision'][:10], row['review'])
    if args.online:
        with ThreadPoolExecutor(4) as pool:
            jobs = [pool.submit(verify, model, row, public_file) for model, row in entries.items()]
            count = sum(job.result() for job in jobs)
        print(f'Matched {len(entries)} public manifests and {count} documents.')
        print('Check live terms and proposed use separately. No training authorization issued.')


if __name__ == '__main__':
    main()
