import json
from pathlib import Path
import os
import shutil
base=Path(os.getenv("MOSS_RUNS", "runs")).resolve()
mixed = ['[general]\ncaption_extension = ".txt"\nshuffle_caption = false\n']
for size in ('square','uhd'):
    source=base/size
    d=base/(size+'_tiled')
    d.mkdir(exist_ok=True)
    for path in [*source.glob('*.png'),*source.glob('*.txt'),*source.glob('*_moss_te.npz')]:
        if not (d/path.name).exists():
            shutil.copyfile(path,d/path.name)
    (base/(d.name+'.toml')).write_text((base/(size+'.toml')).read_text().replace(json.dumps(str(source)), json.dumps(str(d))))
    block=(base/(d.name+'.toml')).read_text().split('[[datasets]]',1)[1]
    mixed.append('[[datasets]]'+block.replace('num_repeats = 3','num_repeats = 1'))
(base/'mixed.toml').write_text(''.join(mixed))
