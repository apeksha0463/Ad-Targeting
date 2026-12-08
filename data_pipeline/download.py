"""Download TaobaoAd_x1 (2.44 GB zip), extract train/test and verify MD5."""
import argparse
import hashlib
import shutil
import zipfile
from pathlib import Path

from . import config


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/raw")
    raw = Path(ap.parse_args().raw_dir)
    raw.mkdir(parents=True, exist_ok=True)

    from huggingface_hub import hf_hub_download
    zip_path = hf_hub_download(config.REPO_ID, config.ZIP_NAME,
                               repo_type="dataset", local_dir=raw)

    with zipfile.ZipFile(zip_path) as z:
        for name, expected in config.MD5.items():
            member = next(m for m in z.namelist()
                          if Path(m).name == name and "__MACOSX" not in m)
            with z.open(member) as src, open(raw / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
            got = md5sum(raw / name)
            if got != expected:
                raise SystemExit(f"{name}: MD5 mismatch ({got})")
            print(f"{name}: OK")


if __name__ == "__main__":
    main()
