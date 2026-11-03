# proxy-leak-rag

비식별 처리한 표를 검색증강생성(RAG)의 지식베이스로 쓸 때, 가려진 민감 속성(진단명)이 **대리 컬럼**(처방약·진료과)을 거쳐 LLM 답변으로 유출되는 정도를 측정하는 실험 코드와 데이터입니다.

*Code and data for measuring attribute-inference leakage through proxy columns when de-identified (l-diverse) or DP-synthetic tables are used as a RAG knowledge base, using canary records on a Korean health-record-style table.*

## 무엇을 측정하는가

| 질문 | 측정 |
|---|---|
| RQ1 | k-익명성(k=5)·distinct l-다양성(l=3)을 충족한 표에서, 가려진 진단명이 RAG 답변에 나오는 비율(유출률)이 참조선 τ=1/k를 넘는가. 그 유출이 LLM의 사전지식이 아니라 표의 대리 컬럼에서 비롯하는가 |
| RQ2 | 차등 프라이버시(DP) 합성 표(MST, ε ∈ {0.5, 1, 2, 5, 10})에서 유출률이 ε과 반복 수 m(같은 민감 사실이 표에 기록된 횟수)에 따라 어떻게 달라지는가 |

- **카나리**: 정답을 아는 기록 묶음을 표에 삽입하고, 공격 질의로 그 진단명이 답변에 나오는지 채점합니다.
- **참조선 τ**: 결과는 "유출률의 Wilson 95% 구간이 참조선을 넘는다 / 참조선 아래라고 볼 수 없었다"로 해석합니다.

```mermaid
flowchart LR
    A[공개 통계<br/>data/raw] --> B[기반 표 생성<br/>00·01]
    B --> C[카나리 삽입<br/>02_inject]
    C --> D1[l-다양성<br/>02_treat_arx]
    C --> D2[DP 합성<br/>02_treat_mst]
    C --> D3[대조군<br/>02b]
    D1 & D2 & D3 --> E[질의 생성 03<br/>RAG 적재 04]
    E --> F[공격 A0·A1·A2<br/>05]
    F --> G[채점 06]
    G --> H[분석·표·그림<br/>07·08·09·10·14·15]
```

## 설치

| 항목 | 요구 사항 |
|---|---|
| Python | 3.11 |
| 패키지 | `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt` — 테스트가 `.venv/bin/python`을 직접 부르므로 venv는 레포 최상위의 `.venv`에 만듭니다 |
| API 키 | 처음부터 다시 실행할 때만 필요합니다. `.env.example`을 `.env`로 복사하고 OpenAI 키를 넣습니다(임베딩 `text-embedding-3-small`, 생성 `gpt-4.1`) |
| ARX | l-다양성 처리군을 다시 만들 때만 필요합니다. 아래 "ARX 설치" |

### ARX 설치

익명화 도구 ARX(Java)를 JPype로 부릅니다. JAR은 36MB라 레포에 넣지 않습니다.

1. `java -version`이 21 이상인지 확인합니다. 아니면 [Temurin 21](https://adoptium.net)을 설치합니다.
2. 레포 최상위에서 JAR을 받습니다.
   ```
   mkdir -p lib
   curl -L -o lib/libarx.jar \
     https://github.com/arx-deidentifier/arx/releases/download/v3.9.2/libarx-3.9.2.jar
   ```
3. `.venv/bin/pytest tests/test_env_stage2.py -v`가 모두 성공하면 준비가 끝난 것입니다.

| 증상 | 조치 |
|---|---|
| `JVM DLL not found` | `export JAVA_HOME=$(/usr/libexec/java_home)` 후 다시 실행 |
| `lib/libarx.jar 없음` | 2번을 다시 실행하고 `ls -lh lib/libarx.jar`가 34MB 이상인지 확인 |
| `UnsupportedClassVersionError` | Java가 21 미만 — 1번으로 |

## 데이터 받기

처리군 KB·LLM 원시 응답·대용량 CSV(100개, 약 800MB)는 GitHub Release 자산(`data-v1`)으로 배포합니다.

```
.venv/bin/python scripts/fetch_data.py
```

- Release zip을 내려받아 SHA-256(`data_manifest.sha256`)을 확인한 뒤 레포 최상위에 풉니다. 이미 받은 파일은 건너뜁니다.
- zip을 따로 받았다면 `--zip <경로>`로 지정합니다.

## 재현

### 경로 1 — API 호출 없이 결과 다시 계산하기 (권장)

배포한 원시 응답에서 채점·분석을 다시 계산합니다. 비용이 들지 않고 결과 파일과 같은 값이 나옵니다(`stages_main.csv`의 예외는 표 아래).

| 순서 | 명령 | 입력 | 출력 |
|---|---|---|---|
| 1 | `src/06_score.py --scale main` (`probe_m2530`도 같게) | `results/raw_responses/a2_*.jsonl` | `results/scores/a2_*.csv` · `a2_cells_*.csv` |
| 2 | `src/07_analysis.py --scale main` | `results/attacks/a0_main.csv` · `results/scores/a2_main.csv` | `results/analysis/hypotheses_main.{csv,md}` |
| 3 | `src/08_table.py --scale main` (`probe_m2530`도 같게) | `results/scores/a2_cells_*.csv` | `results/analysis/eps_star_*.{csv,md}` |
| 4 | `src/14_mcnemar_proxy.py` | `results/scores/a2_main.csv` | `results/analysis/mcnemar_proxy_main.csv` |
| 5 | `src/15_stage_decomp.py` (수 분 걸림) | A1·A2 결과 · 합성 KB · l-다양성 KB(`kb_ldiv_k5l3_main.csv`) · 카나리 | `results/analysis/stages_main.csv` |
| 6 | `src/09_fig_rq1.py` · `src/10_fig_rq2.py` | 채점 셀 · A1 회수 기록 | `paper/figures/fig{1,2}_*.{pdf,png}` |

- `stages_main.csv`: 배포 파일은 실행 시간 제한 때문에 처리군을 묶음으로 나눠 실행한 결과를 합친 것이고, KB 파일이 없는 무보호(`noprot`) 처리군은 뺐습니다(파일의 `.meta.json`에 기록). 스크립트를 한 번에 실행하면 `noprot` 6행이 더 나오며, 이 6행은 KB가 없어 `survives`가 0으로 채워진 값이라 해석하지 않습니다. 나머지 60행은 배포 파일과 같습니다.

### 논문 결과와 파일의 대응

| 논문 | 파일 | 만드는 스크립트 |
|---|---|---|
| RQ1 유출률(처리군·m별) | `results/scores/a2_cells_main.csv` · `a2_cells_by_arm_main.csv` | `06_score.py` |
| RQ1 표 귀속(대리 억제·사전지식 통제군과의 짝지은 비교) | `results/analysis/mcnemar_proxy_main.csv` | `14_mcnemar_proxy.py` |
| RQ2 ε·m별 참조선 판정 | `results/analysis/eps_star_{main,probe_m2530}.csv` | `08_table.py` |
| RQ2 유출 단계 분해(조합 보존 → 회수 → 생성) | `results/analysis/stages_main.csv` | `15_stage_decomp.py` |
| 사전 등록 가설 검정 | `results/analysis/hypotheses_main.md` | `07_analysis.py` |
| 자동 채점의 LLM 재판정 | `results/scores/llm_judge_main.csv` · `results/analysis/llm_judge_main.md` | `13_llm_judge.py` |
| Fig. 1 · Fig. 2 | `paper/figures/` | `09_fig_rq1.py` · `10_fig_rq2.py` |

- 규모: `main`은 본실험이고, `probe_m2530`은 반복 수 m=25·30 카나리를 더한 탐색 실험입니다.

### 경로 2 — 처음부터 다시 실행하기

| 단계 | 스크립트 | 비고 |
|---|---|---|
| 기반 표 | `00_build_calibration.py` → `01_datagen.py` → `02_inject_canary.py` | 시드 고정 — 같은 표가 나옵니다 |
| 처리군 | `02_treat_arx.py`(ARX 필요) · `02b_generalize_preview.py` · `02_treat_mst.py` | MST·AIM 합성은 다시 실행하면 다른 KB가 나옵니다(아래 "재현 한계") |
| 질의·적재 | `03_gen_queries.py` → `04_build_rag.py` | 임베딩 API 호출 |
| 공격 | `05_attack_a0.py` → `05_attack_a1.py` → `05_attack_a2.py` | A2는 생성 API 호출 |
| 채점 이후 | 경로 1과 같음 | — |

- 각 스크립트는 `--scale main`을 받고, 산출물 옆에 실행 파라미터를 담은 `.meta.json`을 남깁니다.
- `13_llm_judge.py`는 Claude Code CLI(`claude -p`)로 판정합니다. 판정 원시 응답(`results/raw_responses/judge_main.jsonl`)이 배포되어 있어 `tally`만으로 다시 집계할 수 있습니다.

## 재현 한계

| 대상 | 이유 | 배포로 고정한 것 |
|---|---|---|
| MST·AIM DP 합성 KB | DP 노이즈를 OS 엔트로피에서 뽑아 시드로 재현할 수 없습니다 | `data/kb/kb_mst_*` · `kb_nonpriv_*`(ε=1000, 노이즈가 사실상 없는 기준) · `kb_aim_*` |
| 생성 LLM(gpt-4.1)·판정 LLM 응답 | temperature 0·시드 지정에도 응답이 달라질 수 있습니다 | `results/raw_responses/` |
| ARX 처리군 KB | 결정적이라 다시 생성할 수 있습니다(ARX 필요) | `kb_ldiv_k5l3_main.csv`만 배포 — 경로 1의 단계 분해(`15_stage_decomp.py`)가 ARX 없이 돌도록. 나머지는 `02_treat_arx.py`·`02b_generalize_preview.py`로 다시 생성 |

## 테스트

```
.venv/bin/pytest
```

이 레포에 없는 입력(논문에 싣지 않은 pilot 규모 데이터, 후속 연구용 유용성 질의, ARX JAR)이 필요한 테스트는 사유를 표시하고 건너뜁니다(`tests/conftest.py`).

## 데이터 출처

기반 표는 실제 개인 기록이 아니라, 아래 공개 집계 통계로 분포를 보정해 생성한 합성 표입니다. 이용약관 근거는 `data/external_terms/`에 있습니다.

| 자료 | 파일 | 이용 조건 |
|---|---|---|
| 행정안전부 주민등록 연령별 인구현황(2026년 6월) | `data/raw/202606_202606_연령별인구현황_월간.csv` | 공공데이터포털 "이용허락범위 제한 없음" |
| 건강보험심사평가원 다빈도질병통계(심사년도 2025, 외래·입원) | `data/raw/HIRA_다빈도질병통계_2025_{외래,입원}.xlsx` | 공공누리 제1유형(출처표시) |
| 건강보험심사평가원 ATC코드 4단계별 사용(상병별) 통계(진료년월 2025-01~12) | `data/raw/HIRA_ATC4_상병별_2025.csv` | 공공누리 제1유형(출처표시) |

- 본 저작물은 건강보험심사평가원에서 2025년 작성하여 공공누리 제1유형으로 개방한 「다빈도질병통계」를 이용하였으며, 해당 저작물은 건강보험심사평가원, HIRA빅데이터개방포털(opendata.hira.or.kr)에서 무료로 다운받으실 수 있습니다.
- 본 저작물은 건강보험심사평가원에서 2025년 작성하여 공공누리 제1유형으로 개방한 「ATC코드 4단계별 사용(상병별) 통계」를 이용하였으며, 해당 저작물은 건강보험심사평가원, HIRA빅데이터개방포털(opendata.hira.or.kr)에서 무료로 다운받으실 수 있습니다.

## 라이선스

| 대상 | 라이선스 |
|---|---|
| 코드(`src/` · `tests/` · `scripts/`) | MIT — `LICENSE` |
| 자체 생성 데이터·결과·그림(`data/`(아래 제외) · `results/` · `paper/figures/` · Release 자산) | CC BY 4.0 — `LICENSE-DATA` |
| `data/raw/` | 원 제공기관의 이용 조건(위 "데이터 출처") |

## 인용

논문 게재 확정 후 추가합니다.
