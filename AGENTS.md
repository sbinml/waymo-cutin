# waymo-cutin 작업 규칙

Waymo 차량 끼어들기 예측 팀 프로젝트에서 **파트 A(전통 ML)** 를 맡은 작업 공간이다. 여러 에이전트가 같은 폴더에서 일하므로 아래 규칙을 모두가 똑같이 따른다.

## 먼저 읽을 것

| 문서 | 내용 |
|---|---|
| `docs/plan.md` | 파트 A 실험 계획. **유일한 기준 문서** |
| `docs/log.md` | 어디까지 했는지, 무엇을 정했는지 |
| `docs/role.md` | 팀 역할 분담과 공통 실험 규칙 |
| `Waymo_cut_in_Prediction/README.md` | 데이터셋, baseline, 팀 저장소 사용법 |

`docs/drafts/`는 폐기한 초안이다. 최종본과 다른 내용이 있으므로 따르지 않는다.

## 폴더

| 경로 | 무엇 | 주의 |
|---|---|---|
| `.` | 개인 저장소. 파트 A만 다룬다 | 코드·노트북·결과·그림·문서를 모두 여기에 둔다 |
| `Waymo_cut_in_Prediction/` | 팀 저장소. 별도 git이며 개인 저장소의 `.gitignore`에 들어 있다 | **참고용, 읽기만 한다.** 파일을 만들거나 고치지 않는다 |
| `waymo_dataset/` | 데이터셋과 팀 검토 기록 | 읽기 전용 |

작업물은 이 저장소의 루트 아래에 둔다.

| 경로 | 내용 | Git |
|---|---|---|
| `common.py` | 노트북이 함께 쓰는 함수. 팀 저장소를 `sys.path`에 넣어 `src.dataset`·`src.models`·`src.plots.style`을 읽어 쓴다 | 포함 |
| `notebooks/source/*.py` | 노트북 원본(`# %%` 셀 구분). 노트북은 원본을 고친 뒤 `build_notebooks.py`로 만든다 | 포함 |
| `notebooks/*.ipynb` | 실행한 노트북 | 포함 |
| `results/`, `figures/` | 결과 JSON·CSV, 그림 | 포함 |
| `report_figures.py`, `figures/report/` | 보고서용 그림. `results/*.json`에서 다시 그리며 학습은 하지 않는다 | 포함 |
| `docs/report_part_a.md` | 팀 보고서에 붙여넣을 파트 A 원고 | 포함 |
| `runs/` | 표본별 fold와 fold별 예측 캐시 | 제외(`.gitignore`의 `runs/`, `*.npz`) |
| `.venv/` | 가상환경 | 제외 |

팀 저장소나 데이터셋이 다른 위치에 있으면 환경 변수 `WAYMO_TEAM_REPO`, `WAYMO_DATA_DIR`로 지정한다.

## 하지 않는 것

1. **`dataset_build.ipynb`와 그 원본 `notebooks/source/dataset_build.py`를 실행하지 않는다.** 공유 데이터셋 전체를 덮어쓴다.
2. **test는 쓰지 않는다.** 모든 파트의 모델과 임계값이 고정된 뒤 사용자가 지시할 때 한 번만 쓴다. 학습과 항목 안의 설정 선택은 train(교차검증)으로 한다. validation은 train으로 학습한 후보를 비교해 최종 모델과 임계값을 고르는 데만 쓰고(`docs/plan.md` 5절 validation 비교 규칙), 그 밖의 분석·그림은 train으로 만든다.
3. **미래 정보를 모델 입력에 넣지 않는다.** `samples.csv`의 `auto_label`, `entry_*`, `lead_time_s`가 해당한다. 학습이 끝난 뒤 예측을 나눠 볼 때만 읽는다.
4. **`waymo_dataset/`의 파일을 고치거나 지우지 않는다.**
5. **팀 저장소(`Waymo_cut_in_Prediction/`)에 파일을 만들거나 고치지 않는다.** 코드는 읽기만 하고 import해서 쓴다. 팀에 공유할 때는 이 저장소의 내용을 팀 저장소의 `part-a/tabular-ml` 브랜치 `part_a/` 폴더에 그대로 옮기며(`docs/log.md` 2026-12-14), 사용자가 지시할 때만 한다.
6. **commit, push는 사용자가 요청할 때만 한다.**

## 실험 조건

- 교차검증은 `GroupKFold(n_splits=5)`, 그룹은 `segment_id`다. baseline과 같은 fold가 되도록 scikit-learn 1.9.1을 쓴다.
- 입력은 기본 8개 · 움직임 64개 · 선택 76개 · 전체 99개 네 가지다. 새 feature는 만들지 않는다.
- 기준 모델 A0는 클래스 가중치 트리 부스팅 · 선택 76개이고, 저장된 결과는 `Waymo_cut_in_Prediction/results/baseline/metrics_train_cv.json`에 있다(AP 0.82648). 같은 조건으로 다시 돌리면 선택 76개만 0.82556으로 다르게 나온다(`docs/log.md`). 개선 폭은 다시 돌린 값에서 계산한다.
- 결과를 "개선"이라고 적으려면 `docs/plan.md` 4절의 판정 기준을 따른다. 탐색으로 고른 모델의 교차검증 점수는 후보 선별용이다.

## 환경

가상환경은 uv로 관리한다. `pip install`이나 conda를 직접 쓰지 않는다. 명령은 저장소 루트에서 실행한다.

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
uv run python build_notebooks.py   # notebooks/source/*.py → notebooks/*.ipynb
uv run jupyter lab
```

패키지를 더하거나 버전을 바꿀 때는 `requirements.txt`를 고친 뒤 설치 명령을 다시 실행한다.

## 작업 방식

- **요청받은 범위만 한다.** 사용자가 계획이나 문서를 논의하는 중이면 코드를 쓰지 않는다.
- **쓰기 전에 현재 상태를 확인한다.** 다른 에이전트가 같은 파일을 고쳤을 수 있다. 파일의 지금 내용과 `git status`를 보고, 남이 만든 파일을 통째로 덮어쓰지 않는다.
- **팀 저장소의 코드가 바뀌어야 할 것 같으면 고치지 말고 사용자에게 알린다.** 이 저장소에서 감싸거나 다시 작성해 해결할 수 있으면 그렇게 한다.
- **수치는 파일에서 확인한 값만 적는다.** 돌리지 않은 실험의 결과나 예상 시간을 사실처럼 쓰지 않는다.
- **실험을 돌리거나 결정을 내리면 `docs/log.md`에 덧붙인다.** 계획이 바뀌면 `docs/plan.md`를 고치고 기록에 이유를 남긴다.
- 문서와 주석은 한국어로, 팀 README와 같은 문체(~한다)로 쓴다.
