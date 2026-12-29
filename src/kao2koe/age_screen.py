"""Local, evaluation-only age estimate for the synthetic development voices."""
import hashlib
import sys

from .pilot import digest

MODEL = 'audeering/wav2vec2-large-robust-24-ft-age-gender'
REVISION = 'bad2737f529168bc3d3fcd97edfaba9583c7d36d'
HASH = '5868cc9548a1dba701654ae4e0599104ba734eb0b3f0a03384f9180d2dfb06a5'
CONFIGS = {
    'config.json': 'ba3723c2258e4d5531e0fb51956d7b64389cfebeadc311e96df10c312a1c08b2',
    'preprocessor_config.json': '60ca5a31e13f69ee2fbf147504c8676db5f6398fd7a6b12294341dff838edfcf',
}


def band(age):
    return 'under40' if age < 40 else '40to59' if age < 60 else '60plus'


def load_age(folder, stream=False):
    """Use the published mean pool and regression head. No remote code or gender scoring."""
    import torch
    from safetensors.torch import load
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2Config, Wav2Vec2FeatureExtractor, Wav2Vec2Model

    for name, expected in CONFIGS.items():
        if digest(folder / name) != expected:
            raise ValueError('Unknown age config')
    weights = sys.stdin.buffer.read() if stream else (folder / 'model.safetensors').read_bytes()
    if hashlib.sha256(weights).hexdigest() != HASH:
        raise ValueError('Unexpected age checkpoint')
    state = load(weights)
    del weights
    torch.set_num_threads(4)
    features = Wav2Vec2FeatureExtractor.from_pretrained(folder, local_files_only=True)
    config = Wav2Vec2Config.from_json_file(folder / 'config.json')
    with torch.device('meta'):
        model = Wav2Vec2Model(config)
    core = {k.removeprefix('wav2vec2.'): v for k, v in state.items() if k.startswith('wav2vec2.')}
    prefix = 'encoder.pos_conv_embed.conv.'
    for i, suffix in enumerate(('weight_g', 'weight_v')):
        if prefix + suffix in core:
            core[prefix + f'parametrizations.weight.original{i}'] = core.pop(prefix + suffix)
    model.load_state_dict(core, strict=True, assign=True)
    model.eval()
    head = {k: v for k, v in state.items() if k.startswith('age.')}

    def layer(x, name):
        return torch.nn.functional.linear(x, head[name + '.weight'], head[name + '.bias'])

    @torch.inference_mode()
    def estimate(audio):
        y = resample_poly(audio, 1, 3).astype('float32')
        x = features(y, sampling_rate=16000, return_tensors='pt').input_values
        pooled = model(x).last_hidden_state.mean(dim=1)
        result = layer(torch.tanh(layer(pooled, 'age.dense')), 'age.out_proj')
        if not torch.isfinite(result).all():
            raise ValueError('Invalid age estimate')
        return round(100 * result.item(), 3)

    return estimate


def main():
    import argparse
    from pathlib import Path
    import soundfile as sf

    from .auditions import checked, verified_wav
    from .compatibility import write
    from .similarity import read_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('runs'))
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--stream', action='store_true', help='read safetensors from stdin')
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--adaptive', action='store_true', help='M2.9 vs reviewed M2.8 masters')
    args = parser.parse_args()
    run = args.root / ('m2.9' if args.adaptive else 'm2.8')
    jobs = checked(run)
    if args.adaptive:
        previous = args.root / 'm2.8'
        prior = read_json(previous / 'paired-private.json')['selected']
    else:
        previous = args.root / 'm2.7'
        prior = read_json(previous / 'candidates.json')['candidates']
    if len(prior) != 72 or len(jobs) != 216:
        raise ValueError('Expected the approved development pilot')
    estimate = load_age(args.checkpoint, args.stream)
    scores = {}
    for folder, records in [(previous, prior), (run, jobs)]:
        for r in sorted(records, key=lambda row: (row['language'], row['take'], row['clip'])):
            path, stats = verified_wav(folder, r['clip'], wait=args.wait)
            if folder == previous and stats['sha256'] != r['sha256']:
                raise ValueError('M2.7 audio changed')
            y, sr = sf.read(path)
            if sr != 48000 or y.ndim != 1:
                raise ValueError('Expected mono master at 48 kHz')
            scores[stats['sha256']] = estimate(y)
            if len(scores) % 24 == 0:
                print('Age estimates', len(scores), flush=True)
    write(run / 'age.json', dict(model=MODEL, revision=REVISION, estimates=scores))


if __name__ == '__main__':
    main()
