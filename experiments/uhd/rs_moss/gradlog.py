"""grad.jsonl: the size of the gradient at every step, before the limit that sd-scripts puts on it (--max_grad_norm).

A gradient above the limit is scaled down to it. --focus counts errors on skin and veins more, which makes the gradients
of those pictures larger, and a limit that is always reached takes that away again. This only watches: values stay on
the GPU and are read together now and then, so training neither changes nor waits at every step.

python -m rs_moss.gradlog $MOSS_RUNS/<run>/grad.jsonl shows what the limit did.
"""
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys

BANDS = ((0, .55), (.55, .85), (.85, 1.01))  # Noise levels. Faint lines form in the middle.
EVERY = 50


class Log:
    def __init__(self, path, limit, start=0):
        self.path, self.limit, self.start = Path(path), limit, start
        self.rows, self.now, self.norm = [], None, None

    def watch(self, accelerator):
        original = accelerator.clip_grad_norm_

        def clip(*args, **kw):
            self.norm = original(*args, **kw)
            return self.norm

        accelerator.clip_grad_norm_ = clip

    def batch(self, latents, timesteps, batch):
        # 16 pixels per latent.
        self.now = dict(size=[16 * n for n in latents.shape[:-3:-1]], marked=batch.get("focus") is not None), timesteps.detach().float().max() / 1000

    def step(self, number):
        if self.now is not None and self.norm is not None:
            (row, noise), norm = self.now, self.norm.detach().float()
            self.rows.append((dict(step=self.start + number, **row), noise, norm))
        self.now = self.norm = None
        if len(self.rows) >= EVERY:
            self.write()

    def write(self):
        if not self.rows:
            return
        import torch
        values = torch.stack([torch.stack((noise.to(norm.device), norm)) for _, noise, norm in self.rows]).tolist()
        with self.path.open("a") as out:
            for (row, *_), (noise, norm) in zip(self.rows, values):
                print(json.dumps(dict(row, noise=round(noise, 4), norm=norm, limit=self.limit)), file=out)
        self.rows = []


def report(rows):
    broken = [r for r in rows if not isfinite(r["norm"])]
    rows = [r for r in rows if isfinite(r["norm"])]
    alarm = [f"✗ 기울기가 숫자가 아닌 스텝 {len(broken)}개, 처음은 {broken[0]['step']}번째. 학습이 망가졌을 수 있습니다. 바로 사용자에게 알리세요", ""] if broken else []
    if not rows:
        return "\n".join(alarm or ["아직 기록이 없습니다. 50스텝마다 씁니다"])
    limited = lambda r: min(r["norm"], r["limit"]) if r["limit"] else r["norm"]
    lines = alarm + [f"스텝 {len(rows)}개, 제한 {rows[0]['limit']:g}", "",
             "| 노이즈 | 스텝 | 제한에 걸린 비율 | 기울기 크기 (가운데 값) | 피부 표시가 있는 그림 | 없는 그림 | 표시의 효과: 제한 전 → 후 |", "|---|---|---|---|---|---|---|"]
    for low, high in BANDS:
        some = [r for r in rows if low <= r["noise"] < high]
        if not some:
            continue
        on, off = ([r for r in some if r["marked"] is flag] for flag in (True, False))
        middle = lambda group, size=lambda r: r["norm"]: median(map(size, group)) if group else None
        show = lambda x: "" if x is None else f"{x:.3g}"
        effect = f"{middle(on) / middle(off):.2f}배 → {middle(on, limited) / middle(off, limited):.2f}배" if on and off and middle(off) else ""
        cut = sum(bool(r["limit"]) and r["norm"] > r["limit"] for r in some) / len(some)
        lines.append(f"| {low}~{min(high, 1)} | {len(some)} | {cut:.0%} | {show(middle(some))} | {show(middle(on))} ({len(on)}) | {show(middle(off))} ({len(off)}) | {effect} |")
    return "\n".join(lines + [
        "", "'제한에 걸린 비율'이 높고 표시의 효과가 제한 뒤에 1배에 가까워지면, 피부와 핏줄이 있는 그림이 다른 그림보다 더 크게 배우는 효과는 사라진 것입니다.",
        "그래도 한 그림 안에서 피부 3배, 핏줄 5배의 비중은 그대로입니다. 표시가 있는 그림과 없는 그림은 내용도 다르므로 배수는 참고만 하세요."])


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if not path.parent.is_dir():
        sys.exit(f"No such run: {path.parent}")
    print(report([json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []))
