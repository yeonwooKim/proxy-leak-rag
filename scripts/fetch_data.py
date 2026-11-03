"""Release 자산(data-v1 zip)을 받아 SHA-256을 확인하고 레포 최상위에 푼다.

표준 라이브러리만 쓴다. 기본 URL은 git remote(origin)의 GitHub 레포에서 만든다.
  python scripts/fetch_data.py               # 내려받기 → 검증 → 풀기
  python scripts/fetch_data.py --zip FILE    # 이미 받은 zip 사용
  python scripts/fetch_data.py --url URL     # 다른 주소에서 받기
"""
import argparse
import hashlib
import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = "data-v1"
ZIP_NAME = "proxy-leak-rag-data-v1.zip"
MANIFEST = ROOT / "data_manifest.sha256"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest() -> dict:
    out = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, path = line.split("  ", 1)
            out[path] = digest
    return out


def default_url() -> str:
    remote = subprocess.run(["git", "remote", "get-url", "origin"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    m = re.search(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$", remote)
    if not m:
        sys.exit("git remote origin에서 GitHub 레포를 찾지 못했습니다. --url 또는 --zip을 지정하세요.")
    return f"https://github.com/{m.group(1)}/releases/download/{TAG}/{ZIP_NAME}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, help="이미 받은 zip 경로")
    ap.add_argument("--url", help="zip 주소(기본: origin 레포의 Release 자산)")
    a = ap.parse_args()

    manifest = read_manifest()
    files = {p: d for p, d in manifest.items() if p != ZIP_NAME}
    todo = [p for p, d in files.items() if not (ROOT / p).exists() or sha256(ROOT / p) != d]
    if not todo:
        print(f"이미 모두 있습니다({len(files)}개).")
        return

    zpath = a.zip or ROOT / ZIP_NAME
    if not zpath.exists():
        url = a.url or default_url()
        print(f"내려받는 중: {url}")
        urllib.request.urlretrieve(url, zpath)
    if ZIP_NAME in manifest and sha256(zpath) != manifest[ZIP_NAME]:
        sys.exit(f"zip의 SHA-256이 data_manifest.sha256과 다릅니다: {zpath}")

    with zipfile.ZipFile(zpath) as z:
        for p in todo:
            z.extract(p, ROOT)
    bad = [p for p in todo if sha256(ROOT / p) != files[p]]
    if bad:
        sys.exit("SHA-256이 맞지 않는 파일: " + ", ".join(bad))
    print(f"{len(todo)}개를 풀고 검증했습니다.")


if __name__ == "__main__":
    main()
