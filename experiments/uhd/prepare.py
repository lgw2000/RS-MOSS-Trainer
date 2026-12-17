from pathlib import Path
import os
import shutil
import json
base=Path(os.getenv("MOSS_RUNS", "runs")).resolve()
root=Path(os.getenv("MOSS_WALLPAPERS", "/usr/share/wallpapers"))
sources={name: root/name/"contents/images/5120x2880.png" for name in ("Altai", "Coast")}
for path in sources.values():
    if not path.is_file():
        raise SystemExit(f"Missing input: {path}. See RUN.md before creating a new dataset.")
for size,w,h in [('square',2048,2048), ('uhd',3840,2160)]:
    d=base/size
    d.mkdir(parents=True,exist_ok=False)
    for s in ('Altai','Coast'):
        shutil.copyfile(sources[s],d/(s+'.png'))
        (d/(s+'.txt')).write_text(f'landscape wallpaper, {s}\n')
    (base/(size+'.toml')).write_text(f"""[general]
caption_extension = ".txt"
shuffle_caption = false
[[datasets]]
resolution = [{w}, {h}]
batch_size = 1
enable_bucket = false
[[datasets.subsets]]
image_dir = {json.dumps(str(d))}
num_repeats = 3
""")
