"""Download the public dataset file if it is not already present."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

DESTINATION = Path("data/raw/heg_sample_data.csv")
DATASET = "jhonatankobylarz/one-of-the-biggest-brazilian-cancers-center"


def download(anonymous: bool) -> None:
    env = os.environ.copy()
    with tempfile.TemporaryDirectory() as home:
        if anonymous:
            env["HOME"] = home
            env["KAGGLE_CONFIG_DIR"] = home
            env["KAGGLEHUB_CACHE"] = str(Path(home) / "cache")
            for key in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
                env.pop(key, None)
        command = (
            "import kagglehub, shutil, sys; "
            "p = kagglehub.dataset_download(sys.argv[1], path='heg_sample_data.csv'); "
            "shutil.copyfile(p, sys.argv[2])"
        )
        subprocess.run([sys.executable, "-c", command, DATASET, str(DESTINATION)],
                       env=env, check=True)


def main() -> int:
    if DESTINATION.exists():
        print(f"{DESTINATION} already exists; skipping download.")
        return 0
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    try:
        download(anonymous=True)
    except (subprocess.CalledProcessError, OSError):
        DESTINATION.unlink(missing_ok=True)
        if (os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")) or (
            os.environ.get("KAGGLE_API_TOKEN")
        ):
            try:
                download(anonymous=False)
                return 0
            except (subprocess.CalledProcessError, OSError):
                DESTINATION.unlink(missing_ok=True)
        print(
            "Download failed. Set KAGGLE_USERNAME and KAGGLE_KEY (or KAGGLE_API_TOKEN) "
            "and retry, or manually download heg_sample_data.csv from Kaggle into data/raw/.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
