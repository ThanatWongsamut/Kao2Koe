"""Generate a local inspection sheet for one character or a blank review form."""
import argparse
from pathlib import Path
import hashlib
import io
import json
import zipfile
from PIL import Image
from . import design as d


def template():
    return dict(plan=d.fingerprint(d.plan()), reviewer='', records=[
        dict(file=j['file'], ratings='', quality_failure=None, corner_mark=None, comment='')
        for j in d.jobs()])


def sheet(root, key, width=356):
    """Two rows of three images. Inspect the original pixel corner below each."""
    if key not in d.BRIEFS:
        raise ValueError('unknown character')
    height = width*5//4
    step = height+82
    result = Image.new('RGB', (3*width, 2*step), '#deded9')
    for j,style in enumerate(d.STYLES):
        with zipfile.ZipFile(root/f'{key}-{style}.zip') as z:
            panel = json.loads(z.read('manifest.json'))
            if panel['plan'] != d.fingerprint(d.plan()):
                raise ValueError('incorrect plan')
            for i, seed in enumerate(d.SEEDS):
                name = f'{key}-{style}-{seed}.png'
                blob = z.read(name)
                if hashlib.sha256(blob).hexdigest() != panel['images'][i]['sha256']:
                    raise ValueError('incorrect image digest')
                with Image.open(io.BytesIO(blob)) as img:
                    if img.size != (d.WIDTH,d.HEIGHT):
                        raise ValueError('incorrect dimensions')
                    result.paste(img.resize((width,height),Image.Resampling.LANCZOS),(i*width,j*step))
                    corner = img.crop((d.WIDTH-146,d.HEIGHT-39,d.WIDTH,d.HEIGHT))
                    result.paste(corner.resize((292,78)), (i*width+(width-292)//2,j*step+2+height))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--brief', choices=list(d.BRIEFS))
    args = parser.parse_args()
    if args.brief:
        sheet(args.folder,args.brief).save(args.folder/f'review-{args.brief}.png')
    else:
        with (args.folder/'review.json').open('x') as out:
            json.dump(template(), out, indent=2)
