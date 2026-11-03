import subprocess
import pytest
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import common


@pytest.mark.needs("arx")
def test_ARX_JAR_경로가_정의되고_파일이_존재한다():
    assert common.ARX_JAR == ROOT / "lib" / "libarx.jar"
    assert common.ARX_JAR.exists(), (
        "lib/libarx.jar 없음 — README의 'ARX 설치' 절차로 내려받아야 한다")
    assert common.ARX_JAR.stat().st_size > 30 * 1024 * 1024


def test_find_jvm이_실존하는_libjvm을_반환한다():
    p = Path(common.find_jvm())
    assert p.name == "libjvm.dylib"
    assert p.exists()


@pytest.mark.needs("arx")
def test_JVM이_실제로_기동되고_ARX클래스를_로드한다():
    """jpype 경로 자동탐색은 이 환경에서 실패한다 — 명시 경로가 동작하는지 확인."""
    code = (
        "import jpype, jpype.imports, sys;"
        "sys.path.insert(0, 'src');"
        "import common;"
        "jpype.startJVM(common.find_jvm(), classpath=[str(common.ARX_JAR)]);"
        "from org.deidentifier.arx.criteria import KAnonymity, DistinctLDiversity;"
        "print('OK', KAnonymity(5).getK());"
        "jpype.shutdownJVM()"
    )
    r = subprocess.run([str(ROOT / ".venv" / "bin" / "python"), "-c", code],
                       capture_output=True, text=True, cwd=ROOT)
    assert "OK 5" in r.stdout, r.stderr[-2000:]


def test_pkg_version이_설치본을_읽는다():
    assert common.pkg_version("pandas") == "2.3.3"
    assert common.pkg_version("jpype1") is not None
    assert common.pkg_version("존재하지않는패키지") is None


def test_requirements가_설치본과_일치한다():
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "pandas==2.3.3" in req
    assert "smartnoise-synth==" in req
    assert "jpype1==" in req


def test_lib디렉토리가_gitignore된다():
    r = subprocess.run(["git", "check-ignore", "-v", "lib/libarx.jar"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, "lib/libarx.jar 이 gitignore 되지 않음 (36MB)"
