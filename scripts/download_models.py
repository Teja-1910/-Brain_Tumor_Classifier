"""Download the trained models (*.pth) from the project's GitHub Release into results/checkpoints/.

    python scripts/download_models.py              # latest release
    python scripts/download_models.py --tag models-v1

The models are too big for the git repository itself (ConvNeXt V2 is over GitHub's 100 MB file limit),
so they are attached to a GitHub Release. Files that are already downloaded are skipped.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO = "Teja-1910/-Brain_Tumor_Classifier"
ROOT = Path(__file__).resolve().parent.parent


def _get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "model-downloader"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def _download(url: str, dest: Path, size: int) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "model-downloader"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            print(f"\r  {dest.name}: {done / 1e6:6.1f} / {size / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dest)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default=None, help="release tag (default: the latest release)")
    ap.add_argument("--out", default=str(ROOT / "results" / "checkpoints"))
    args = ap.parse_args()

    api = f"https://api.github.com/repos/{REPO}/releases/" + (f"tags/{args.tag}" if args.tag else "latest")
    try:
        release = _get_json(api)
    except Exception as e:  # no release yet, no internet, ...
        sys.exit(f"Could not read the release ({api}): {e}")
    assets = [a for a in release.get("assets", []) if a["name"].endswith(".pth")]
    if not assets:
        sys.exit(f"Release {release.get('tag_name')} has no .pth files.")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"Release {release['tag_name']}: {len(assets)} model file(s) -> {out}")
    for a in assets:
        dest = out / a["name"]
        if dest.exists() and dest.stat().st_size == a["size"]:
            print(f"  {a['name']}: already downloaded")
            continue
        _download(a["browser_download_url"], dest, a["size"])
    print("Done. Start the demo with:  python app.py")


if __name__ == "__main__":
    main()
