"""Level-match local audition previews using FFmpeg."""
import base64
import re
import subprocess


def ffmpeg(*args):
    return subprocess.run(['ffmpeg', '-nostdin', '-hide_banner', '-nostats', *args],
                          capture_output=True, check=True)


def levels(path):
    log = ffmpeg('-i', str(path), '-af', 'ebur128=peak=true', '-f', 'null', '-').stderr.decode()
    summary = log.split('Summary:')[-1]
    return (float(re.search(r'I:\s*([-\d.]+) LUFS', summary)[1]),
            float(re.search(r'Peak:\s*([-\d.]+) dBFS', summary)[1]))


def encode(path, offset):
    result = ffmpeg('-loglevel', 'error', '-i', str(path), '-af', f'volume={offset:.2f}dB',
                    '-ac', '1', '-ar', '48000', '-codec:a', 'libmp3lame', '-b:a', '128k',
                    '-f', 'mp3', '-')
    return 'data:audio/mpeg;base64,' + base64.b64encode(result.stdout).decode()


def previews(pair):
    values = [levels(file) for file in pair]
    target = min([-21] + [loudness - peak - 2 for loudness, peak in values])
    return [encode(path, target - loudness) for path, (loudness, _) in zip(pair, values, strict=True)]


def pcm_previews(pair):
    """Uncompressed 48 kHz WAV with the same per-pair level rule as the MP3 player."""
    from io import BytesIO
    import numpy as np
    import soundfile as sf

    values = [levels(file) for file in pair]
    target = min([-21] + [loudness - peak - 2 for loudness, peak in values])
    result = []
    for path, (loudness, _) in zip(pair, values, strict=True):
        data, sr = sf.read(path)
        samples = data * 10 ** ((target - loudness) / 20)
        if sr != 48000 or samples.ndim != 1 or not np.isfinite(samples).all() or np.max(abs(samples)) >= 1:
            raise ValueError('Invalid PCM preview')
        buffer = BytesIO()
        sf.write(buffer, samples, sr, format='WAV', subtype='PCM_16')
        result.append('data:audio/wav;base64,' + base64.b64encode(buffer.getvalue()).decode())
    return result
