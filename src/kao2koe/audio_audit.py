"""M2.9 English master and preview diagnostics. Flags belong to pairs."""
import argparse
import base64
import json
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf
from scipy.signal import correlate, welch

from .adaptive_results import validate
from .compatibility import write
from .pilot import digest
from .preprocess import require
from .similarity import read_json


def db(x):
    return float(10 * np.log10(max(float(x), 1e-14)))


def waveform(y):
    require(y.ndim == 1 and len(y) >= 4800 and np.isfinite(y).all(), 'invalid waveform')
    rms2 = float(np.mean(y ** 2))
    require(rms2 > 1e-12, 'silent audio')
    freq, density = welch(y, fs=48000, nperseg=2048)
    frames = y[:len(y)//480*480].reshape(-1, 480)
    envelope = np.mean(frames ** 2, axis=1)
    active = np.flatnonzero(envelope > rms2 / 1000)
    core = envelope[active[0]:active[-1]+1]
    silent = core < rms2 / 1000
    spans = np.diff(np.flatnonzero(np.diff(np.r_[False, silent, False])))[::2]
    hf = db(density[freq >= 8000].sum()/density.sum())
    presence = db(density[(freq >= 4000) & (freq < 8000)].sum()/density.sum())
    return dict(seconds=len(y)/48000, peak_dbfs=db(np.max(np.abs(y))**2), rms_dbfs=db(rms2),
                clipped=int(np.any(np.abs(y) >= .9999)), max_step_db=db(np.max(np.abs(np.diff(y)))**2/rms2),
                tail_db=db(np.mean(y[-960:]**2)/rms2), silence_ms=10*int(max(spans, default=0)),
                presence_db=presence, hf_db=hf, low_hf=int(hf < -32))


def align(master, decoded):
    """Return the integer sample lag, fitted gain and energy ratio after alignment."""
    delay = int(np.argmax(correlate(decoded, master, method='fft'))) - len(master) + 1
    require(abs(delay) <= 4800, 'suspicious preview delay')
    x = master[max(0, -delay):]
    y = decoded[max(0, delay):]
    n = min(len(x), len(y))
    require(n >= .98 * len(master), 'truncated preview')
    x, y = x[:n], y[:n]
    gain = np.sum(x*y) / np.sum(x*x)
    require(gain > 0, 'invalid preview gain')
    reference = x * gain
    return delay, float(gain), db(np.mean(reference**2)/max(np.mean((y-reference)**2), 1e-16))


def decode(uri):
    require(uri.startswith('data:audio/mpeg;base64,'), 'expected embedded MP3')
    pcm = subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'mp3', '-i', 'pipe:0',
                          '-f', 'f32le', '-ac', '1', '-ar', '48000', '-'],
                         input=base64.b64decode(uri.split(',', 1)[1], validate=True),
                         capture_output=True, check=True).stdout
    return np.frombuffer(pcm, dtype='<f4').astype('float64')


def metrics(rows):
    fields = ['seconds', 'peak_dbfs', 'rms_dbfs', 'max_step_db', 'tail_db', 'silence_ms', 'presence_db', 'hf_db']
    if 'preview_ratio_db' in rows[0]:
        fields.extend(['preview_ratio_db', 'preview_peak_dbfs'])
    summary = dict(recordings=len(rows), low_hf=sum(r['low_hf'] for r in rows),
                   near_full_scale=sum(r['clipped'] for r in rows),
                   strong_tail=sum(r['tail_db'] > -15 for r in rows),
                   long_pause=sum(r['silence_ms'] >= 250 for r in rows),
                   medium_exact=sum(r['medium_edits'] == 0 for r in rows),
                   small_exact=sum(r['small_edits'] == 0 for r in rows))
    summary['medians'] = {k: round(float(np.median([r[k] for r in rows])), 3) for k in fields}
    if 'preview_ratio_db' in rows[0]:
        summary.update(preview_overload=sum(r['preview_peak_dbfs'] >= 0 for r in rows),
                       worst_preview_ratio_db=round(min(r['preview_ratio_db'] for r in rows), 3))
    return summary


def investigate(root, player):
    _, _, settings = validate(root)
    prior = read_json(root / 'm2.8/paired-private.json')
    cards = json.JSONDecoder().raw_decode(player.read_text(encoding='utf-8').split('const data=', 1)[1])[0]
    versions = {(k, r['character'], r['letter']): r for k in ('baseline', 'selected')
                for r in prior[k] if r['language'] == 'en'}
    rows = []
    for card in cards:
        if card['language'] != 'en':
            continue
        for pair in card['pairs']:
            for voice in pair['voices']:
                version = voice['version']
                require(version in ('M2.7', 'M2.8'), 'unexpected player version')
                key = 'baseline' if version == 'M2.7' else 'selected'
                r = versions.pop((key, card['id'], pair['letter']))
                path = root / version.lower() / 'audio' / (r['clip'] + '.wav')
                require(digest(path) == r['sha256'] == voice['sha256'], 'wrong source')
                x, rate = sf.read(path)
                require(rate == 48000, 'wrong sample rate')
                y = decode(voice['audio'])
                delay, gain, ratio = align(x, y)
                entry = settings[card['id']][r['direction']]
                rows.append(dict(version=version, character=card['id'], letter=pair['letter'],
                                 quality_flag=entry['reason'] == 'Audio quality',
                                 medium_edits=r['medium_edits'], small_edits=r['small_edits'],
                                 clip=r['clip'], sha256=r['sha256'], delay=delay, gain=gain,
                                 preview_ratio_db=ratio, preview_peak_dbfs=db(np.max(np.abs(y))**2),
                                 **waveform(x)))
    require(not versions and len(rows) == 48, 'missing English masters')
    write(root / 'm2.9/english-private.json', rows)
    summary = {v: {label: metrics([r for r in rows if r['version'] == v and r['quality_flag'] == flag])
                   for label, flag in [('tagged', True), ('other', False)]} for v in ('M2.7', 'M2.8')}
    write(root / 'm2.9/english.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('player', type=Path)
    parser.add_argument('--root', type=Path, default=Path('runs'))
    args = parser.parse_args()
    investigate(args.root, args.player)
