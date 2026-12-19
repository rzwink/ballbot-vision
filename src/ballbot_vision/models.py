"""Finding and downloading compiled Hailo models (.hef).

Models come from the Hailo Model Zoo and are not shipped with this package. Download them once:

    ballbot-vision download              # yolov11m + the two depth models
    ballbot-vision download yolov11x     # another detector

They are stored in ``$BALLBOT_MODELS`` if set, else ``~/.local/share/ballbot-vision/models``.
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path
from typing import Iterable, List

ZOO_URL = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/{zoo}/{arch}/{name}.hef"
ZOO_VERSION = "v2.17.0"          # matches HailoRT 4.23 (hailo-all 5.1 on Raspberry Pi OS)
DEFAULT_MODELS = ("yolov11m", "scdepthv3", "fast_depth")
DETECTORS = ("yolov11s", "yolov11m", "yolov11l", "yolov11x", "yolov8m", "yolov8l", "yolov8x")


def model_dir() -> Path:
    env = os.environ.get("BALLBOT_MODELS")
    if env:
        return Path(env).expanduser()
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return data / "ballbot-vision" / "models"


def find_model(name_or_path: str) -> Path:
    """Resolve "yolov11m", "yolov11m.hef" or a path to an existing .hef file."""
    p = Path(name_or_path).expanduser()
    if p.is_file():
        return p
    fname = p.name if p.suffix == ".hef" else p.name + ".hef"
    for d in (model_dir(), Path.cwd(), Path.cwd() / "models"):
        if (d / fname).is_file():
            return d / fname
    raise FileNotFoundError(
        f"Model {fname} not found in {model_dir()}. Download it with:  ballbot-vision download {p.stem}")


def download(names: Iterable[str] = DEFAULT_MODELS, arch: str = "hailo8", zoo: str = ZOO_VERSION,
             dest: Path | None = None, force: bool = False) -> List[Path]:
    """Download model(s) from the Hailo Model Zoo. `arch` is "hailo8" or "hailo8l"."""
    dest = Path(dest) if dest else model_dir()
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for name in names:
        name = Path(name).stem
        target = dest / f"{name}.hef"
        if target.is_file() and not force:
            print(f"{name}: already in {dest}")
            out.append(target)
            continue
        url = ZOO_URL.format(zoo=zoo, arch=arch, name=name)
        tmp = target.with_suffix(".part")
        print(f"{name}: downloading {url}", flush=True)
        with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
            total, got = int(r.headers.get("Content-Length") or 0), 0
            while chunk := r.read(1 << 20):
                f.write(chunk); got += len(chunk)
                if total and sys.stdout.isatty():
                    print(f"\r  {got / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
        if sys.stdout.isatty():
            print()
        tmp.rename(target)
        out.append(target)
    return out
