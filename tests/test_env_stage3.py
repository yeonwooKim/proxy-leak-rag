import subprocess
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common


def test_신규_의존성이_설치되어_있다():
    for pkg, ver in [("chromadb", "1.5.9"), ("openai", "2.53.0"),
                     ("python-dotenv", "1.2.2")]:
        assert common.pkg_version(pkg) == ver, f"{pkg} 버전 불일치"


def test_requirements가_신규_의존성을_고정한다():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for line in ["chromadb==1.5.9", "openai==2.53.0", "python-dotenv==1.2.2"]:
        assert line in req, f"requirements.txt에 {line} 없음"


def test_chroma_디렉토리가_gitignore된다():
    (ROOT / ".chroma").mkdir(exist_ok=True)
    (ROOT / ".chroma" / ".probe").touch()
    r = subprocess.run(["git", "check-ignore", "-v", ".chroma/.probe"],
                       capture_output=True, text=True, cwd=ROOT)
    (ROOT / ".chroma" / ".probe").unlink()
    assert r.returncode == 0, "`.chroma/`가 gitignore 되지 않음 — 벡터DB가 커밋될 위험"


def test_env_예시_파일이_있고_실제_env는_추적되지_않는다():
    assert (ROOT / ".env.example").exists()
    r = subprocess.run(["git", "check-ignore", ".env"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0


@pytest.mark.needs("pilot")
def test_ARMS가_파일럿_6종을_정의하고_경로가_실재한다():
    assert set(common.arms_for("pilot")) == {"noprot", "prior_baseline", "ldiv_k5l3",
                                "mst_e2", "mst_e10", "nonpriv"}
    for arm in common.arms_for("pilot"):
        p = common.arm_path(arm, "pilot")
        assert p.exists(), f"{arm}: {p} 없음"


def test_arm_키가_chroma_컬렉션명_제약을_만족한다():
    """Chroma는 3~512자 [a-zA-Z0-9._-]만 허용하고 시작·끝이 영숫자여야 한다."""
    import re
    for arm in common.ARMS:
        name = f"pilot_{arm}"
        assert re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{1,510}[a-zA-Z0-9]", name), name
