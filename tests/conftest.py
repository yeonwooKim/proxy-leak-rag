"""공개하지 않은 입력이 필요한 테스트를 사유와 함께 건너뛴다.

이 레포에는 논문에 싣지 않은 규모(pilot·probe_main)의 데이터, 후속 연구용 유용성 질의,
ARX JAR(별도 설치)가 없다. 그 입력으로 검증하던 테스트는 지우지 않고
`@pytest.mark.needs("그룹")`을 붙여, 입력이 모두 있을 때만 실행한다.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

NEEDS = {
    "pilot": ("파일럿 규모 데이터(논문 미보고, 이 레포에 미포함)", [
        "data/base/base_injected_pilot.csv", "data/base/canaries_pilot.csv",
        "data/kb/kb_ldiv_k5l3_pilot.csv", "data/kb/kb_prior_baseline_pilot.csv",
        "data/kb/kb_mst_e2_r1_pilot.csv"]),
    "probe_main": ("probe_main 규모 데이터(논문 미보고, 이 레포에 미포함)", [
        "data/base/canaries_probe_main.csv"]),
    "utility": ("유용성 질의(후속 연구 범위, 이 레포에 미포함)", [
        "data/queries/utility_queries_main.csv", "data/queries/utility_queries_pilot.csv"]),
    "arx": ("ARX JAR 미설치 — README의 'ARX 설치' 절차로 lib/libarx.jar를 받는다", [
        "lib/libarx.jar"]),
}


def pytest_configure(config):
    config.addinivalue_line("markers", "needs(*groups): 해당 입력이 있을 때만 실행")


def pytest_sessionstart(session):
    """파일럿 기반 표는 시드 고정이라 늘 같게 나온다. 여러 테스트가 이 표를 읽으므로
    없으면 실행 순서와 상관없이 먼저 만든다."""
    import subprocess
    py = str(ROOT / ".venv" / "bin" / "python")
    for script, out in [("01_datagen.py", "base_pilot_10k.csv"),
                        ("02_inject_canary.py", "base_injected_pilot.csv")]:
        if not (ROOT / "data" / "base" / out).exists():
            subprocess.run([py, str(ROOT / "src" / script), "--scale", "pilot"],
                           check=True, cwd=ROOT, capture_output=True)


def pytest_runtest_setup(item):
    for mark in item.iter_markers("needs"):
        for group in mark.args:
            reason, paths = NEEDS[group]
            missing = [p for p in paths if not (ROOT / p).exists()]
            if missing:
                pytest.skip(f"{reason}: {', '.join(missing)}")
