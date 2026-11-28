# 파트 A 마스터 실험 계획서 · 전통 ML 기반 3초 이내 끼어들기(Cut-in) 예측

- **담당 파트**: 파트 A (전통 ML — Logistic Regression · Random Forest · HistGradientBoosting · XGBoost · LightGBM)
- **작성일**: 2026-11-28
- **실행 형식**: 대화형 Jupyter Notebook (`.ipynb`) 중심 실험 + 결과 JSON/그림 자동 아카이빙
- **근거 문서**: [docs/role.md](role.md), [Waymo_cut_in_Prediction/README.md](../Waymo_cut_in_Prediction/README.md), [metrics_train_cv.json](../Waymo_cut_in_Prediction/results/baseline/metrics_train_cv.json)

---

## 1. 실험 목적 및 핵심 연구 질문 (Research Questions)

옆 차로의 상대 차량이 **앞으로 3초 이내에 기준 차량 앞으로 끼어들지(`label = 1`)**를 과거 1초 시계열과 현재 도로·주변 차량 요약 feature만으로 예측한다. 파트 A는 전통 머신러닝 모델군의 성능을 극대화하는 동시에, 프로젝트 전체(파트 B·C·D)가 참조할 **신뢰할 수 있는 비교 기준선(Benchmark Ceiling)**과 **도메인 해석 근거**를 확립하는 역할을 맡는다.

본 실험 계획은 다음 네 가지 질문에 답하도록 설계한다.

1. **RQ1 · 부스팅 알고리즘과 정규화 상한**: 동일한 입력과 동일한 주행 구간(`segment_id`) 분할에서 `XGBoost`와 `LightGBM`(및 정교한 하이퍼파라미터·불균형 튜닝)은 기존 `HistGradientBoosting` 기준 모델(AP `0.8265`)을 **통계적으로 유의미하게** 넘어서는가?
2. **RQ2 · 선형·배깅 모델의 한계와 전처리 효과**: 결측 지시자(`MissingIndicator`), 비선형 분위수 변환, 규제 강도·가중치를 조정한 **로지스틱 회귀**와 **랜덤 포레스트**는 부스팅 모델 대비 어디까지 근접하며, 왜 기본 베이스라인의 가중치 로지스틱 회귀에서는 AP가 급락(`0.616 → 0.451`)했는가?
3. **RQ3 · 타 파트(B·C·D) 비교 기준선 확립**: 신경망 계열 모델들과 공정하게 대조할 수 있도록 4종 입력 묶음(`basic_8`, `motion_64`, `selected_76`, `engineered_99`) 각각에서 전통 ML이 달성하는 최고 성능은 얼마인가?
4. **RQ4 · 취약 구간(조기 탐지·일반 차량)의 원인 규명**: 진입 2~3초 전 구간(현재 Recall `46.2%`, 특히 2.5~3.0초 `32.9%`)과 일반 기준 차량(`other_vehicle`, AP `0.811` vs Waymo 차량 `0.873`)의 성능 격차는 모델 선택/튜닝으로 줄일 수 있는가, 아니면 과거 1초 관측 정보 자체의 물리적 한계인가?

---

## 2. 데이터셋 버전 정합성 및 비교 기준선(Baseline) 명세

### 2.1 데이터셋 버전 대조 (수치 혼선 방지)

문서마다 인용된 기준 점수가 미세하게 다른 이유는 **사람 검토 반영 전후의 데이터셋 버전 차이** 때문이다. 본 계획의 모든 실험은 저장소에 구축된 최신 **2026-11-23 데이터셋**을 기준으로 수행하고, 보고서에는 두 버전의 관계를 명시한다.

| 구분 | 2026-11-20 초기 구축본 (`role.md` 기재) | **2026-11-23 사람 검토 반영본 (실제 실험 대상)** | 비고 |
|---|---:|---:|---|
| `train` 표본 수 (파일 40개) | 117,508건 | **117,502건** | 의견 갈림·보류 6건 제외, 사람 확정 314건 반영 |
| `train` 양성 수 (양성 비율) | 1,600건 (1.362%) | **1,585건 (1.349%)** | 음성 115,917건 · 음성/양성 비 **73.134 : 1** |
| `validation` 표본 수 (파일 12개) | 29,274건 | **29,274건** | 최종 후보·임계값 선정 전까지 점수/라벨 비열람 |
| `test` 표본 수 (파일 12개) | 24,404건 | **24,404건** | 전 파트 실험 종료 후 마지막 1회만 평가 |
| 기준 모델(`boosting_balanced · selected_76`) AP | 0.828 | **0.8265** (`0.82648`) | **실험 내 동일 fold 재현값(`A0`)을 직접 비교 기준으로 사용** |

### 2.2 입력 Feature 4종 구조와 결측치(`NaN`) 특성

[summary.json](../Waymo_cut_in_Prediction/results/data_analysis/summary.json) 및 [feature_summary.csv](../Waymo_cut_in_Prediction/results/data_analysis/feature_summary.csv) 분석 결과에 따른 입력별 특성은 다음과 같다.

| 입력 이름 | 열 수 | 구성 내용 | 결측치(`NaN`) 현황 | 연결되는 타 파트 비교 기준 |
|---|---:|---|---|---|
| `basic_8` | 8 | 현재 상대 거리·속도, 상대 차량 1초 변위, 두 차량 현재 속력 | **결측 0개 열** (완전 관측) | 파트 B (8개 입력 MLP 비교선) |
| `motion_64` | 64 | 0.2/0.5/1.0초 변화율, 2차 곡선 추세·곡률, 1~3초 예상 위치 등 순수 움직임 | **결측 0개 열** (완전 관측) | **파트 C (GRU/LSTM/TCN 비교선)** |
| `selected_76` | 76 | 99개 중 상관 필터(`\|r\| ≥ 0.95` 18개 제거) + 순열 중요도로 고른 부분집합 | 도로·차선 관련 일부 열 결측 포함 | **파트 A 주 탐색 입력** · 파트 B 비교선 |
| `engineered_99` | 99 | 움직임 64개 + 도로·차선·주변 차량 간격 35개 전체 | **도로 35개 중 23개 열 결측 존재** | **파트 B · 파트 D (BEV-CNN/GNN 비교선)** |

> **전처리 핵심 시사점**: 결측은 모두 지도/차선 매칭이 불가능하거나 전방 40m 내 차선이 갈라지는 등의 도로 기하 상황에서 발생한다(예: `lane_sep_ahead_40` 12.99%, `inner_line_dist` 2.87%, `own_off_rate_10` 2.01%, `d_ref_lane_rate_10` 1.96%, `time_to_ref_lane` 1.96%). 따라서 **트리 부스팅 3종은 Imputer 없이 `NaN` 자체 분기를 학습**시키고, **로지스틱 회귀·랜덤 포레스트는 중앙값 대치 시 `MissingIndicator(add_indicator=True)` 추가 여부를 반드시 비교**해야 결측 자체에 담긴 도로 상황 정보를 잃지 않는다.

### 2.3 현행 Baseline 전체 성능표 (`train` 5-fold OOF, 2026-11-23 데이터셋)

| 모델 (`train_baseline.py`) | `basic_8` (AP / F1) | `motion_64` (AP / F1) | `selected_76` (AP / F1) | `engineered_99` (AP / F1) |
|---|---:|---:|---:|---:|
| `logistic` (C=1, L2) | 0.0628 / 0.1447 | 0.4163 / 0.4928 | 0.6162 / 0.6358 | 0.6168 / 0.6349 |
| `logistic_balanced` | 0.0396 / 0.0852 | 0.2862 / 0.4248 | 0.4506 / 0.5407 | 0.4508 / 0.5413 |
| `random_forest` (`balanced_subsample`) | 0.4866 / 0.5095 | 0.6774 / 0.6373 | 0.7750 / 0.7164 | 0.7723 / 0.7119 |
| `boosting` (HistGB, 가중치 없음) | **0.5062** / 0.5126 | 0.6968 / 0.6636 | 0.8196 / 0.7533 | 0.8194 / 0.7524 |
| **`boosting_balanced` (기준 모델 `A0`)** | 0.5002 / **0.5212** | **0.7058** / **0.6687** | **0.8265** / **0.7676** | **0.8265** / **0.7695** |

- **직접 비교 기준(`A0`) 세부 수치** (`boosting_balanced · selected_76`):
  - OOF AP `0.8265` · ROC-AUC `0.9896` · 최대 F1 `0.7676` (임계값 `0.9360`, Precision `0.8347`, Recall `0.7104`, TP `1,126` / FP `223` / FN `459`)
  - 주행 구간 Bootstrap F1 95% 신뢰구간: `[0.7503, 0.7846]`
  - 진입까지 남은 시간별 Recall: `0~1s` **91.1%** (`306/336`) · `1~2s` **86.4%** (`523/605`) · `2~3s` **46.2%** (`297/643`)
  - 기준 차량 종류별 AP: `waymo_sdc` **0.8728** · `other_vehicle` **0.8111**

---

## 3. 절대 준수 실험 규칙 및 검증 구조 (Leakage-Free Protocol)

### 3.1 공통 데이터·특성 통제 규칙

1. **주행 구간 단위 분할 고정**: 모든 교차검증은 `segment_id`를 그룹으로 묶는 `GroupKFold(n_splits=5)`를 사용한다. 다른 파트(특히 Part D) 및 베이스라인과 표본 단위까지 완전히 동일한 5개 평가 fold를 쓰기 위해 **`scikit-learn==1.9.1`**을 고정한다.
2. **미래 정보 입력 원천 차단**: `samples.csv`의 `FUTURE_FIELDS`(`auto_label`, `entry_frame`, `entry_time_s`, `lead_time_s`, `entry_lane_id`, `entry_forward_center_m`)는 모델 입력 행렬 생성 코드에서 아예 참조하지 않는다. `lead_time_s`와 `reference_type`은 학습 종료 후 OOF 예측값을 층화 분석할 때만 읽는다.
3. **신규 파생 Feature 생성 제외**: `src/features.py`는 데이터셋 구축 노트북과 수식을 공유하며 파트 간 입력 통제를 위해 8 / 64 / 76 / 99개 구성을 유지한다(단, 로지스틱 회귀 파이프라인 내부의 스케일링·결측 지시자·분위수 변환처럼 **학습 fold 안에서만 fit되는 전처리 변환기**는 허용).
4. **Validation · Test 격리**:
   - 노트북의 본 실험(Stage 0~6)은 **`train` 분할만 메모리에 인덱싱**하여 수행한다.
   - `validation`은 파트 A의 최종 후보 1~2개를 고르고 분류 임계값(Threshold)을 확정할 때만 별도 셀/단계(Stage 7)에서 실행한다.
   - `test`는 팀 전체 파트의 모델과 임계값이 모두 고정된 후 마지막에 단 1회만 평가한다.
   - `dataset_build.ipynb`는 절대 실행하지 않는다.

### 3.2 외곽 5-Fold 선택 편향(Selection Bias)을 막는 2단계 분할 구조

[summary.json](../Waymo_cut_in_Prediction/results/data_analysis/summary.json)에서 확인되듯 5개 평가 fold 간 AP는 `0.783 ~ 0.847`로 최대 `0.064`까지 차이 난다. 만약 동일한 5개 외곽 평가 fold의 OOF 점수를 보면서 수십 개의 하이퍼파라미터를 고르거나 Early Stopping 시점을 정하면, 외곽 평가 fold에 과적합되어 점수가 낙관적으로 부풀려진다.

이를 방지하기 위해 Part D([scripts/bev/train.py](../Waymo_cut_in_Prediction/scripts/bev/train.py))와 동일한 **2중 그룹 분할(Nested Inner Monitor Split)**을 채택한다.

```mermaid
flowchart LR
    Train["Train 전체<br/>(117,502건 · segment_id 단위)"] --> GKF["Outer GroupKFold(5)<br/>(모델 간 최종 비교용 OOF)"]
    GKF --> Pool["각 Fold의 학습 풀 (80%)"]
    GKF --> Outer["각 Fold의 외곽 평가셋 (20%)<br/>튜닝·Early Stopping 시 비접근"]
    Pool --> SGKF["Inner StratifiedGroupKFold(4)<br/>(seed = 1729 + fold)"]
    SGKF --> Fit["Inner Fit (전체의 60%)<br/>실제 가중치/트리 학습"]
    SGKF --> Mon["Inner Monitor (전체의 20%)<br/>하이퍼파라미터 탐색 & Early Stopping"]
```

- **하이퍼파라미터 무작위 탐색 시**: Fold 1의 `Inner Fit` → `Inner Monitor` AP(필요 시 5개 fold의 `Inner Monitor` 평균 AP)만으로 후보 설정의 순위를 매긴다. 이때 `Outer` 평가셋은 단 한 번도 계산에 쓰이지 않는다.
- **최종 5-Fold OOF 산출 시**: 탐색에서 선택된 상위 고정 설정에 대해서만 5개 외곽 fold의 OOF 예측값을 계산한다.
  - **방식 A (고정 트리 수 재학습)**: `Inner Monitor`에서 찾은 최적 트리 수(`best_iteration`의 중앙값 × `4/3` 보정 또는 탐색된 고정 `n_estimators`)로 학습 풀 전체(80%)를 학습해 `Outer`(20%)를 예측한다.
  - **방식 B (내부 모니터 Early Stopping)**: 각 fold에서 `Inner Fit`(60%)으로 학습하고 `Inner Monitor`(20%) AP로 Early Stopping 한 모델을 복원해 `Outer`(20%)를 예측한다. 두 방식의 성능 차이는 Stage 3에서 직접 검증한다.

---

## 4. 평가 지표 및 통계적 개선 판정 기준

### 4.1 주 지표와 보조·세부 지표

1. **주 지표 — OOF AP (Average Precision, PR-AUC)** 및 **Fold별 AP(5개 값 + 평균·표준편차)**
   - 전체 OOF를 합쳐 계산한 Pooled OOF AP(팀 공통 방식)와 5개 fold 각각의 AP를 나란히 기록해 특정 fold 1개에서만 점수가 튄 착시를 걸러낸다.
2. **분류 운용 지표 — 최대 F1 지점의 F1 · Precision · Recall · Threshold**
   - `src.dataset.validation_threshold`와 동일한 규칙(OOF PR 곡선에서 F1 최대 임계값, 동률 시 높은 임계값)으로 산출하되, 이 값은 **같은 데이터에서 임계값을 고른 탐색적 상한치**임을 표에 명시한다.
3. **공정 조기 탐지 지표 — 동일 정밀도(Precision-Matched) 및 동일 오경보(FP-Matched) Recall**
   - 임계값이 달라지면 단순 Recall 비교가 무의미해진다. 따라서 **기준 모델(`A0`)의 OOF Precision(`0.8347`, 즉 FP ≈ `223건`) 이상을 유지하는 가장 낮은 임계값**에서 전체 Recall과 **`2~3s` 구간(`2.0~2.5s`, `2.5~3.0s`) 조기 탐지 건수·비율**을 비교한다.
4. **층화 지표**:
   - 진입까지 남은 시간 구간별 Recall: 1초 단위(`0~1s`, `1~2s`, `2~3s`) 및 0.5초 단위(`0~0.5s`, `0.5~1.0s`, `1.0~1.5s`, `1.5~2.0s`, `2.0~2.5s`, `2.5~3.0s`)
   - 진입까지 남은 시간 구간별 부분 AP: `(해당 시간대 양성 + 전체 음성)` 부분집합에서의 AP (임계값 선택과 무관한 순수 순위 품질 비교)
   - 기준 차량 종류별 AP: `waymo_sdc` vs `other_vehicle`

### 4.2 유의미한 개선("개선 채택") 판정 규칙

기준 모델(`A0`) 대비 새 모델의 평균/OOF AP가 소폭 높더라도 우연한 변동일 수 있으므로, 아래 **두 조건을 모두 통과할 때만 실질적 개선으로 채택**한다.

1. **Fold 일관성 조건**: 동일한 5개 외곽 평가 fold에서 짝지어 비교했을 때 **5개 중 4개 이상의 fold에서 AP가 상승**할 것.
2. **구간 단위 Bootstrap 신뢰구간 조건**: 주행 구간(`segment_id`) 단위로 재표집하는 **Paired Cluster Bootstrap(1,000회, `seed=1729`)**에서 두 모델 간 AP 차이($\Delta\text{AP} = \text{AP}_{\text{new}} - \text{AP}_{A0}$)의 **95% 신뢰구간 하한이 `0`보다 클 것**.

> 두 조건을 만족하지 못하면 *"통계적으로 유의한 차이 없음(동등)"*으로 기록하고, **더 단순하고 학습·추론 속도가 빠른 설정**을 채택한다.

---

## 5. 단계별 상세 실험 계획 (Stage 0 ~ Stage 7)

| 단계 | 실험 주제 | 입력 대상 | 핵심 산출물 |
|---|---|---|---|
| **Stage 0** | 데이터 연결 · Fold 해시 고정 · 기준 모델(`A0`) 완전 재현 | `selected_76` (및 기본 20조합 점검) | 재현 검증 로그, 공통 평가·Bootstrap 함수 |
| **Stage 1** | 통제된 1차 가설 실험 (`A0~A4`): 부스팅 3종 × 가중치 유무 | `selected_76` | 알고리즘·가중치 순수 효과 비교표 |
| **Stage 2** | 선형(Logistic) · 배깅(Random Forest) 참조 모델 고도화 | `selected_76` (최적안은 4종 확장) | 비부스팅 최선 성능 및 가중치 AP 급락 원인 규명 |
| **Stage 3** | 부스팅 3종 하이퍼파라미터 탐색 (Inner Monitor 기반) | `selected_76` | 라이브러리별 탐색 이력·최적 설정 OOF 비교 |
| **Stage 4** | 클래스 불균형 심화 (가중치 스펙트럼 · Undersampling + 보정) | `selected_76` | 가중치/샘플링별 AP·PR 곡선·확률 보정 비교 |
| **Stage 5** | 입력 4종(`8 / 64 / 76 / 99`) 확장 평가 및 앙상블 검증 | `basic_8`, `motion_64`, `selected_76`, `engineered_99` | **타 파트(B·C·D) 공식 비교 기준표** 및 블렌딩 결과 |
| **Stage 6** | 취약 구간(`2~3s` · 일반 차량) 심층 분석 및 중요도(SHAP) 해석 | 기준 모델 `A0` vs 파트 A 최고 모델 | 조기 탐지 비교표, 오류 분포 분석, 중요도 그래프 |
| **Stage 7** | Validation 최종 후보·임계값 확정 *(팀 일정에 맞춰 별도 실행)* | 최종 후보 1~2개 | Validation 확정 설정 및 운영 임계값 |

---

### Stage 0 · 환경 세팅, 데이터 정합성 및 기준 모델(`A0`) 재현

- 로컬 데이터셋(`waymo_dataset/dataset` → `Waymo_cut_in_Prediction/data/dataset` 연결 또는 경로 자동 감지)을 `src.dataset.load_dataset()`으로 불러와 `train` 표본 수(`117,502`), 양성 수(`1,585`), 주행 구간 중복 0건을 확인한다.
- 5개 외곽 fold와 내부 모니터 분할의 `sample_id` 해시를 기록해 노트북 전체 실험이 완전히 같은 분할을 쓰도록 고정한다.
- `A0`(`HistGradientBoosting`, `lr=0.07, max_leaf_nodes=15, min_samples_leaf=60, max_iter=200, l2=1.0, class_weight="balanced", seed=1729`)를 실행해 저장된 [metrics_train_cv.json](../Waymo_cut_in_Prediction/results/baseline/metrics_train_cv.json) 수치(AP `0.82648`, F1 `0.76755`)와 일치하는지 확인한다.

### Stage 1 · 통제된 1차 가설 실험 (`A0 ~ A4`)

하이퍼파라미터 튜닝 전에 **모델 구조(히스토그램 분기 구현 차이)와 양성 클래스 가중치 유무**만의 순수 효과를 먼저 분리해 확인한다. 다섯 설정 모두 `selected_76` 입력, 학습률 `0.07`, 트리 `200`개, L2 규제 `1.0`, `seed=1729`로 통일한다.

| 실험 ID | 알고리즘 | 양성 가중치 설정 | 트리 복잡도 고정 조건 | 검증 목적 |
|---|---|---|---|---|
| **A0** | `HistGradientBoosting` | `class_weight="balanced"` | `max_leaf_nodes=15`, `min_samples_leaf=60` | 저장된 베이스라인 직접 재현 기준 |
| **A1** | `XGBoost` (`hist`) | `scale_pos_weight = 1.0` | `max_leaves=15` (`grow_policy="lossguide"`), `max_depth=0` | 가중치 없는 XGBoost 기본 성능 |
| **A2** | `XGBoost` (`hist`) | 학습 fold의 $N_- / N_+$ (≈ `73.1`) | `max_leaves=15` (`grow_policy="lossguide"`), `max_depth=0` | A1 대비 가중치 효과 및 A0와 동일 조건 비교 |
| **A3** | `LightGBM` | `scale_pos_weight = 1.0` | `num_leaves=15`, `min_child_samples=60` | 가중치 없는 LightGBM 기본 성능 |
| **A4** | `LightGBM` | 학습 fold의 $N_- / N_+$ (≈ `73.1`) | `num_leaves=15`, `min_child_samples=60` | A3 대비 가중치 효과 및 A0와 동일 조건 비교 |

> *참고*: `XGBoost`에서 `tree_method="hist", grow_policy="lossguide", max_leaves=15`를 쓰면 깊이 고정(`max_depth=4`)보다 `HistGradientBoosting`·`LightGBM`의 leaf-wise 트리와 훨씬 공정한 1:1 구조 비교가 가능하다(깊이 기반 `depthwise`는 Stage 3 탐색 공간에 함께 포함).

### Stage 2 · 로지스틱 회귀 및 랜덤 포레스트 고도화

[role.md](role.md)의 파트 A 범위인 전통 비부스팅 모델의 최선치를 확립하고, 선형 모델과 트리 모델 사이의 간극이 어디서 오는지 규명한다.

1. **로지스틱 회귀 (`LogisticRegression`) 실험 축**:
   - **결측 정보 보존**: `SimpleImputer(strategy="median")` 단독 vs **`SimpleImputer(strategy="median", add_indicator=True)`** (도로 결측 23개 열의 결측 여부 이진 특성 추가)
   - **스케일링 및 단조/비선형 변환**: `StandardScaler` vs `RobustScaler`(극단치 완화) vs **`QuantileTransformer(n_quantiles=100, output_distribution="normal")`** 또는 `KBinsDiscretizer`(예: `time_to_ref_lane=20.0` 상한 클리핑 변수 등의 비선형 경계 보완)
   - **규제 및 가중치 조정**: `C ∈ {0.01, 0.1, 1.0, 10.0}`, 패널티 `L2` vs `L1`(`saga`), `class_weight ∈ {None, {0:1, 1:5}, {0:1, 1:15}, "balanced"}`
   - **진단 포인트**: 기존 `logistic_balanced`에서 ROC-AUC는 상승(`0.951 → 0.964`)했음에도 AP가 급락(`0.616 → 0.451`)한 현상이 극단적 가중치(`73.1배`)로 인한 상위 확률 구간 오경보(FP) 유입 때문임을 확인하고, 완화된 가중치(5~15배) 및 비선형 변환 시 AP 회복 폭을 정량화한다.
2. **랜덤 포레스트 (`RandomForestClassifier` / `ExtraTreesClassifier`) 실험 축**:
   - 결측 처리: `SimpleImputer(median, add_indicator=True)` (또는 scikit-learn 1.4+ 트리 자체 `NaN` 지원 비교)
   - 탐색 격자(소규모 12조합, Inner Monitor 기준 선택): `n_estimators=500`, `max_depth ∈ {16, 24, None}`, `min_samples_leaf ∈ {5, 10, 20}`, `max_features ∈ {"sqrt", 0.3}`, `class_weight ∈ {None, "balanced_subsample"}`

### Stage 3 · 부스팅 3종 하이퍼파라미터 탐색 (`Inner Monitor` 기반)

- **대상**: `HistGradientBoosting`, `XGBoost`, `LightGBM` (입력: `selected_76`, 기본 가중치: Stage 1에서 우세한 쪽 기준)
- **탐색 방법**: 각 라이브러리당 **무작위 탐색(Random Search) 35~40회** (`rng = np.random.default_rng(1729)` 고정).
- **누수 없는 평가 절차**:
  1. 모든 시도(Trial)는 **Fold 1의 `Inner Fit`(60%)으로 학습하고 `Inner Monitor`(20%) AP로 순위를 매긴다** (`XGBoost`·`LightGBM`은 최대 1,500 트리 상한 + `Inner Monitor` AP 기준 `early_stopping_rounds=50` 적용).
  2. 라이브러리별 상위 3개 후보를 5개 fold 전체의 `Inner Monitor` 평균 AP로 재확인해 단일 최고 설정 1개를 확정한다.
  3. 확정된 설정만 **Outer 5-Fold OOF**로 평가하고 4.2절의 통계 기준(`4/5 fold 우위` + `Bootstrap 95% CI > 0`)으로 `A0`와 비교한다.

| 하이퍼파라미터 | `HistGradientBoosting` | `XGBoost` (`tree_method="hist"`) | `LightGBM` |
|---|---|---|---|
| 학습률 (`learning_rate`) | `0.015 ~ 0.15` (로그 균등) | `0.015 ~ 0.15` (로그 균등) | `0.015 ~ 0.15` (로그 균등) |
| 트리 구조·크기 | `max_leaf_nodes ∈ {15, 31, 63, 127}` | `grow_policy ∈ {"depthwise", "lossguide"}`<br/>`max_depth ∈ {4, 6, 8}` 또는 `max_leaves ∈ {15, 31, 63, 127}` | `num_leaves ∈ {15, 31, 63, 127}`<br/>`max_depth ∈ {-1, 6, 10}` |
| 잎 최소 표본 / 가중치 | `min_samples_leaf ∈ {20, 40, 80, 150}` | `min_child_weight ∈ [1.0, 50.0]` (로그 균등) | `min_child_samples ∈ {20, 40, 80, 150}` |
| 행 서브샘플링 | — | `subsample ∈ [0.6, 1.0]` | `subsample ∈ [0.6, 1.0]` (`subsample_freq=1`) |
| 열 서브샘플링 | `max_features ∈ [0.5, 1.0]` | `colsample_bytree ∈ [0.5, 1.0]` | `colsample_bytree ∈ [0.5, 1.0]` |
| 정규화 (L1 / L2) | `l2_regularization ∈ [0.1, 20.0]` | `reg_alpha ∈ [0, 5.0]`, `reg_lambda ∈ [0.1, 20.0]` | `reg_alpha ∈ [0, 5.0]`, `reg_lambda ∈ [0.1, 20.0]` |
| 반복 수 결정 | `early_stopping=True` (내부 모니터 분리) | 상한 `1500` + `Inner Monitor` Early Stopping(`50`) | 상한 `1500` + `Inner Monitor` Early Stopping(`50`) |

### Stage 4 · 클래스 불균형 처리 및 확률 보정(Calibration) 비교

Stage 3에서 찾은 최적 부스팅 구조 위에서 양성 비율 `1.35%`를 다루는 전략을 정밀 비교한다.

1. **양성 가중치(`scale_pos_weight`) 스펙트럼 비교**:
   - `w ∈ {1.0 (무가중), 5.0, 8.55 (√(N_-/N_+)), 25.0, 73.13 (N_-/N_+)}` 5단계에서 OOF AP, 최대 F1, 임계값 위치, 리드타임별 Recall 변화를 비교한다.
2. **음성 언더샘플링(Negative Undersampling) + 사전확률 이동 보정(`prior_shift`)**:
   - 학습 fold에서만 양성 전체와 음성 일부(`1:10`, `1:25` 무작위 추출 — 더 안정적인 구성을 위해 서로 다른 시드로 5개 모델을 학습해 평균내는 **EasyEnsemble 스타일 Bagging** 포함)로 학습한다.
   - 평가 시에는 재표집으로 왜곡된 확률을 자연 클래스 비율($p_{\text{nat}} \approx 0.0135$)로 되돌리기 위해 Part D와 동일한 **베이즈 로짓 보정**을 적용한다:
     $$\text{logit}(\hat{p}_{\text{calibrated}}) = \text{logit}(\hat{p}_{\text{sampled}}) + \text{logit}(p_{\text{nat}}) - \text{logit}(p_{\text{sampled}})$$
3. **확률 보정 점검**: 가중치 적용 모델(`p ≈ 0.94`에서 임계값이 형성됨)과 무가중치/로짓 보정 모델의 Reliability Curve(Brier Score)를 확인해 Validation 임계값 전이 시의 안정성을 평가한다.

### Stage 5 · 입력 4종(`8 / 64 / 76 / 99`) 확장 평가 및 앙상블

1. **전통 ML 최종 비교 기준표 완성**:
   - Stage 2~4에서 확정된 **로지스틱 회귀(개선판)**, **랜덤 포레스트(개선판)**, **XGBoost(최적)**, **LightGBM(최적)**, **HistGradientBoosting(최적)**을 4가지 표준 입력(`basic_8`, `motion_64`, `selected_76`, `engineered_99`)에 모두 동일하게 5-fold OOF 평가한다.
   - 특히 `selected_76`과 `engineered_99`(제거된 상관 열 18개·저중요도 열 5개 포함) 사이에서 튜닝된 `XGBoost`/`LightGBM`의 성능 차이를 검증해 기존 feature 선택이 다른 부스팅 라이브러리에서도 유효한지 확인한다.
2. **앙상블(Ensembling) 검증**:
   - **동종 다중 시드 평균**: 단일 최고 모델의 `seed ∈ {1729, 1730, 1731, 1732, 1733}` 5개 예측 평균(분산 감소 효과 확인).
   - **이종 모델 블렌딩**: 확률 스케일이 서로 다를 수 있으므로 각 모델의 확률을 로짓 보정(또는 순위 백분위 변환)한 뒤 `HistGB + XGBoost + LightGBM` 단순 평균 및 `Inner Monitor` 기반 가중 평균의 OOF AP를 단일 최고 모델과 비교한다. 단일 모델 대비 4.2절 통계 기준을 통과할 때만 앙상블 후보를 유지한다.

### Stage 6 · 취약 구간 심층 분석 및 도메인 해석

1. **조기 탐지(`2~3s`) 집중 분석**:
   - 기준 모델(`A0`)과 파트 A 최고 모델의 **동일 Precision(`0.8347`) 맞춤 조건**에서 0.5초 단위(`0~0.5s` … `2.5~3.0s`) Recall과 구간별 부분 AP를 대조한다.
   - `2.0~3.0s` 양성 표본(`643건`) 중 **맞힌 사례(TP)**와 **놓친 사례(FN)**의 핵심 물리량(`lat_speed_from_heading`, `tgt_yaw_rate_2/5/10`, `own_off`, `d_ref_lane`, `time_to_ref_lane`, `tgt_lead_headway`) 분포를 비교한다. 만약 놓친 사례의 현재 횡속도·방향각이 음성 중앙값(`≈ 0`)과 구별되지 않는다면, 이는 *"끼어들기 기동이 진입 2초 전까지는 아직 시작되지 않은 물리적 잠복기 사례"*라는 명확한 도메인 결론을 도출할 수 있다.
2. **기준 차량 종류(`waymo_sdc` vs `other_vehicle`) 편향 원인 분해**:
   - 두 집단 간 양성 비율, 리드타임 분포, 도로 feature 결측률, 주변 차량 밀도(`n_other_near`, `ref_lead_dist`) 차이를 비교해 왜 `waymo_sdc`(AP `0.873`)가 `other_vehicle`(AP `0.811`)보다 일관되게 높은지 설명한다.
3. **Feature 중요도 및 SHAP 해석**:
   - 최고 부스팅 모델 기준 **Split Gain 중요도**, **주행 구간 CV Permutation Importance(AP 감소량)**, 그리고 **TreeSHAP 상위 15개 변수 Beeswarm 요약**을 산출해 움직임 특성(64개)과 도로·주변차 특성(35개)의 상호 기여도를 시각화한다.

### Stage 7 · 최종 후보 압축 및 Validation / Test 평가 프로토콜 *(별도 실행)*

- 본 실험 노트북에서는 `train` 5-fold CV까지만 실행하고 결과를 동결한다.
- 이후 팀 전체 일정에 맞춰 후보 1~2개(최고 단일 부스팅 모델 + 유의미할 경우 앙상블 1개)만 `validation`(`29,274건`)에서 평가하여 최종 모델과 분류 임계값(Threshold)을 확정한다. 신규 후보가 Validation에서 기준 모델(`A0`) 대비 이득을 보이지 않으면 `A0`를 파트 A 최종 모델로 채택한다.
- `test`(`24,404건`)는 모든 파트(A·B·C·D)의 최종 모델이 확정된 후 고정된 임계값으로 단 1회 평가한다.

---

## 6. 대화형 노트북(`.ipynb`) 구성 설계 및 재현·캐싱 규약

실험을 직접 단계별로 실행·점검하기 쉽도록 단일 마스터 노트북(`Waymo_cut_in_Prediction/notebooks/part_a_experiments.ipynb`)을 아래 **10개 셀 블록**으로 모듈화한다.

### 6.1 노트북 셀 구성안

| 섹션 번호 | 셀 역할 | 실행·동작 특징 |
|---|---|---|
| **Sec 0** | 환경·버전 고정 및 경로 자동 탐색 | 로컬(`Waymo_cut_in_Prediction/data/dataset` 또는 `../waymo_dataset/dataset`)과 Colab 경로를 모두 자동 감지. `numpy`, `scikit-learn==1.9.1`, `xgboost`, `lightgbm` 버전 및 CPU 코어 수 기록 |
| **Sec 1** | 데이터 로드(`train` 전용) 및 2중 Fold 생성 | `validation`/`test` 배열은 즉시 분리·봉인. `Outer GroupKFold(5)` 및 `Inner StratifiedGroupKFold(4)` 인덱스 생성 후 SHA-256 해시 검증 |
| **Sec 2** | 실험 실행기 & 디스크 캐싱 유틸리티 | `run_oof_experiment(exp_id, ...)` 정의: 이미 `data/part_a/oof/<exp_id>.npz`와 `results/part_a/runs/<exp_id>.json`이 존재하면 재학습 없이 0.1초 만에 불러오도록 설계(커널 재시작 안전성 보장) |
| **Sec 3** | 평가·통계 검정·시각화 공통 함수 | `detail_metrics`, `precision_matched_metrics`, `paired_segment_bootstrap`(1,000회), 팀 공통 스타일(`src.plots.style`) 로드 |
| **Sec 4** | **Stage 0 & Stage 1 실행** (`A0 ~ A4`) | `A0` 수치 완전 재현 확인 직후 `XGBoost`·`LightGBM` 1차 비교표 즉시 출력 |
| **Sec 5** | **Stage 2 실행** (Logistic & Random Forest) | 결측 지시자·분위수 변환·가중치 실험 및 선형 모델 가중치 AP 급락 진단 플롯 |
| **Sec 6** | **Stage 3 실행** (부스팅 3종 무작위 탐색) | `Inner Monitor` 탐색(진행 상황 실시간 CSV 저장) → 상위 후보 확정 → `Outer 5-Fold OOF` 본평가 |
| **Sec 7** | **Stage 4 실행** (클래스 불균형 & 확률 보정) | `scale_pos_weight` 스펙트럼, Undersampling(`+prior_shift`), Reliability 곡선 비교 |
| **Sec 8** | **Stage 5 실행** (입력 4종 확장 & 앙상블) | `basic_8` · `motion_64` · `selected_76` · `engineered_99` 전체 성능 매트릭스 및 블렌딩 결과 생성 |
| **Sec 9** | **Stage 6 실행** (취약 구간 분석 · SHAP · 최종 내보내기) | 리드타임 0.5초 단위 조기 탐지, 차량 종류별 분석, SHAP 요약 그림 및 최종 요약표(`results/part_a/summary_train_cv.json`, `figures/part_a/*.png`) 일괄 저장 |

### 6.2 Git `.gitignore` 및 Pull Request 공유 규약 (주의 사항)

팀 저장소의 [.gitignore](../Waymo_cut_in_Prediction/.gitignore)에는 `notebooks/*.ipynb`와 `data/`가 제외 목록에 등록되어 있다. 따라서 직접 `.ipynb`로 실험을 진행하되, **팀 저장소에 Pull Request를 올릴 때는 아래 산출물 분리 규칙**을 따른다.

| 경로 (`Waymo_cut_in_Prediction/` 기준) | 저장 파일 | Git 커밋 여부 | 용도 |
|---|---|:---:|---|
| `notebooks/part_a_experiments.ipynb` | 직접 실행·탐색하는 작업용 Jupyter 노트북 | 제외 (`.gitignore`) | 개인 대화형 실험 및 Google Drive 공유 |
| `notebooks/source/part_a_experiments.py` | 실험 완료 후 변환한 `# %%` 셀 구분 파이썬 원본 | **포함 (PR 대상)** | GitHub 코드 리뷰 및 `build_notebooks.py` 호환 재현 |
| `results/part_a/summary_train_cv.json` | 전체 실험 설정, OOF/Fold별 AP, $\Delta\text{AP}$ CI, 조기 탐지·소요 시간 요약표 | **포함 (PR 대상)** | 보고서·타 파트 비교 인용용 공식 수치 |
| `results/part_a/search_trials_*.csv` | Stage 3 `Inner Monitor` 하이퍼파라미터 탐색 기록 | **포함 (PR 대상)** | 하이퍼파라미터 선택 근거 증빙 |
| `figures/part_a/*.png` | 모델 비교, PR·임계값, 리드타임 조기 탐지, SHAP/중요도 그림 (`200 DPI`) | **포함 (PR 대상)** | 발표 슬라이드 및 보고서 삽입용 그림 |
| `data/part_a/oof/*.npz` | 실험별 표본 단위 OOF 예측 확률 배열 및 모델 캐시 | 제외 (`.gitignore`) | 로컬 재실행 캐시 및 사후 오류 분석 |

---

## 7. 보고서·발표용 필수 시각화 목록 (`figures/part_a/`)

모든 그림은 [src/plots/style.py](../Waymo_cut_in_Prediction/src/plots/style.py)의 색상 팔레트·글꼴·해상도(`DPI=200`, `FULL_WIDTH=12.0`)를 그대로 계승하여 기존 그림들과 시각적 통일성을 유지한다.

1. `01_part_a_model_matrix.png`: 4종 입력(`Basic 8` · `Motion 64` · `Selected 76` · `All 99`) × 주요 모델(개선 Logistic · 개선 RF · HistGB · XGBoost · LightGBM)의 OOF AP 및 최대 F1 막대 비교 + $\Delta\text{AP}$ 95% Bootstrap 오차막대.
2. `02_tuning_and_imbalance.png`: Stage 3 `Inner Monitor` 탐색 분포(학습률·잎 수·규제에 따른 AP 변화) 및 Stage 4 양성 가중치/언더샘플링 변화에 따른 AP·Precision·Recall 추이.
3. `03_pr_and_early_detection.png`: 주요 모델 PR 곡선 + **동일 Precision(`0.835`) 고정 시 0.5초 단위 리드타임(`0~0.5s` … `2.5~3.0s`) 조기 탐지 Recall 비교**.
4. `04_weak_regime_diagnosis.png`: ① `2~3s` 구간 TP vs FN의 핵심 물리 feature 분포 비교(잠복기 가설 검증), ② `waymo_sdc` vs `other_vehicle` 성능 격차 요인 분해.
5. `05_feature_importance_shap.png`: 최고 부스팅 모델의 상위 15개 feature 순열 중요도(AP 감소량) 및 TreeSHAP Beeswarm 요약 플롯.

---

## 8. 파트 A 완료 기준 (Definition of Done)

아래 6개 항목이 모두 충족되면 파트 A의 `train` 단계 실험을 완료한 것으로 판정한다.

- [ ] **기준선 일치 확인**: `2026-11-23` 데이터셋(`train` 117,502건 · 양성 1,585건)과 `scikit-learn==1.9.1` `GroupKFold(5)`에서 기준 모델 `A0`의 OOF AP(`0.8265`)가 오차 없이 재현되었다.
- [ ] **전통 ML 전 모델군 비교 완료**: 로지스틱 회귀, 랜덤 포레스트, `HistGradientBoosting`, `XGBoost`, `LightGBM` 5종에 대한 통제 실험 및 `Inner Monitor` 기반 튜닝이 외곽 평가 fold 누수 없이 수행되었다.
- [ ] **통계적 채택 근거 확보**: 모든 신규 후보에 대해 5개 fold 각각의 AP와 주행 구간 단위 Paired Bootstrap $\Delta\text{AP}$ 95% 신뢰구간, 학습·추론 소요 시간(장비·스레드 수 명시)이 기록되었다.
- [ ] **타 파트 비교 기준표 제공**: `basic_8`, `motion_64`, `selected_76`, `engineered_99` 4종 입력 모두에 대한 파트 A 최고 모델의 성능이 `results/part_a/summary_train_cv.json`으로 정리되었다.
- [ ] **도메인·취약 구간 해석 완료**: 동일 Precision 기준 `2~3s` 조기 탐지율, `waymo_sdc` vs `other_vehicle` 편차 원인, 상위 중요 feature(SHAP/Permutation) 분석 그림 5종이 `figures/part_a/`에 생성되었다.
- [ ] **데이터 무결성 준수**: 전 과정에서 미래 정보 열 입력 사용이 0건이며, `validation`·`test` 점수는 단 한 번도 조회·계산하지 않았다.
