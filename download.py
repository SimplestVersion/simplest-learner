"""Download the Quick, Draw! doodles the episode uses, and check every file.

    uv run python download.py                       # all four classes, into data/
    uv run python download.py cat                   # just one
    uv run python download.py --folder some/where   # somewhere else

Each file is about 100 MB. A file is only kept if it loads as a pile of 28x28
doodles and its SHA-256 fingerprint matches the one in config.py.
run_all.py calls the same code, so you don't need to run this first.

Doodles: Quick, Draw! dataset by Google, CC BY 4.0, https://github.com/googlecreativelab/quickdraw-dataset
"""

import argparse
from pathlib import Path

import config
from learner import data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("classes", nargs="*", default=config.DOODLE_CLASSES, help="which classes (default: all four)")
    parser.add_argument("--folder", type=Path, default=config.DATA_DIR, help="where to put them (default: data/)")
    args = parser.parse_args()
    for name in args.classes:
        info = data.download(name, args.folder)
        print(
            f"{name:<6} {info['doodles']:>7,} doodles  sha256 {info['sha256']}  matches episode: {info['matches_episode']}"
        )


if __name__ == "__main__":
    main()
