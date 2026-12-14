# 보고서 원고 · 파트 A (Tabular boosting)

팀 보고서 「Waymo Open Motion Dataset 기반 차량 끼어들기 사전 예측」의 2026-12-15 버전에 맞춘 파트 A 자료다. 이 버전에는 3.3~3.7절 본문이 이미 들어 있고 표와 그림 자리만 비어 있다. 이 파일에는 그 자리에 넣을 표와 그림, 그리고 본문을 결과 파일과 대조한 내용을 적는다. 수치는 모두 `results/*.json`에서 확인한 값이고, 그림은 `report_figures.py`가 같은 파일에서 그린다.

자리를 모두 채운 사본은 `docs/team_report_filled.docx`(PDF는 `docs/team_report_filled.pdf`)다. 이 두 파일은 Git에 넣지 않는다.

## 1. 채운 자리

| 보고서의 자리 | 넣은 것 | 위치 |
|---|---|---|
| `[A4]` | Table 4 (아래 2절) | 3.3절 |
| `[P8]` | `figures/report/01_boosting_comparison.png` | 3.3절, Figure 8 |
| `[P9]` | `figures/report/02_search_history.png` | 3.4절, Figure 9 |
| `[A5]` | Table 5 (아래 2절) | 3.4절 |
| `[A6]` | Table 6 (아래 2절) | 3.5절 |
| `[P10]` | `figures/report/03_early_detection.png` | 3.6절, Figure 10 |
| `[P11]` | `figures/report/04_contributions_calibration.png` | 3.6절, Figure 11 |
| Table 14의 빈 세 행 | Part A 세 모델 (아래 2절) | 7.1절 |

서식도 다른 절에 맞췄다. 본문 문장은 바꾸지 않았다.

- 3.3~3.7의 제목 다섯 개를 일반 문단에서 "제목 2"로 바꿨다.
- Table 4~6의 캡션과 Figure 8~11의 캡션을 다른 표·그림 캡션과 같은 크기(8.5pt)와 간격으로 바꿨다.
- 그림의 폭은 기존 그림과 같다. 그림 4장은 모두 Train 5-fold 결과이고 Validation 수치는 표에만 있다.

## 2. 표

### Table 4 (3.3절)

보고서의 캡션: "Table 4. Train OOF에서 weighted HGB 대비 pooled AP 차이와 95% CI. 검출은 Precision 0.864 이상에서 Recall을 최대화한 2~3초 전 건수(총 643건), 시간은 4 threads로 학습한 다섯 fold의 합이다."

| 모델 | 양성 가중치 | Pooled AP | ΔAP (95% CI) | 개선 fold | 2~3초 검출 | 학습 시간 |
|---|---|---|---|---|---|---|
| Weighted HGB | balanced | 0.826 | — | — | 273 / 643 | 41.3초 |
| XGBoost | 1 | 0.816 | −0.010 (−0.015, −0.004) | 1/5 | 234 / 643 | 5.4초 |
| XGBoost | 음성/양성 비 | 0.823 | −0.003 (−0.006, +0.000) | 2/5 | 267 / 643 | 5.7초 |
| LightGBM | 1 | 0.817 | −0.008 (−0.015, −0.002) | 0/5 | 253 / 643 | 4.6초 |
| LightGBM | 음성/양성 비 | 0.812 | −0.013 (−0.019, −0.008) | 0/5 | 261 / 643 | 4.9초 |

출처: `results/stage1_comparison.json`. ΔAP의 표기는 Table 10(BEV)과 같은 형식이다.

### Table 5 (3.4절)

보고서의 캡션: "Table 5. 내부 검증에서 정한 설정과 Train OOF 결과. 최소 조건은 HGB와 LightGBM의 leaf당 표본 수, XGBoost의 min_child_weight다. 검출 기준은 Table 4와 같다."

열이 10개가 되면 한 쪽 폭에 들어가지 않아 Table 6·13처럼 모델을 열로, 항목을 행으로 두었다.

| 항목 | Tuned HGB | Tuned XGBoost | Tuned LightGBM |
|---|---|---|---|
| Learning rate | 0.046 | 0.015 | 0.044 |
| 최대 leaf 수 | 31 | 127 | 127 |
| 최소 조건 | 40 | 1.39 | 40 |
| 행 / 열 sampling 비율 | — / 0.80 | 0.76 / 0.61 | 0.77 / 0.72 |
| L2 계수 | 0.21 | 16.9 | 1.28 |
| 양성 가중치 | balanced | 음성/양성 비 | 1 |
| 반복 수 | 529 | 1,379 | 638 |
| Pooled AP | 0.839 | 0.842 | 0.840 |
| ΔAP (95% CI) | +0.013 (+0.009, +0.018) | +0.017 (+0.013, +0.021) | +0.015 (+0.010, +0.020) |
| 개선 fold | 5/5 | 5/5 | 5/5 |
| 2~3초 검출 | 282 / 643 | 281 / 643 | 291 / 643 |

출처: `results/stage5_search.json`의 `chosen`, `outer_cv`, `comparisons_reference_only`. ΔAP는 weighted HGB 대비 값이다.

### Table 6 (3.5절)

보고서의 캡션: "Table 6. Validation 성능. 각 모델의 F1을 최대화하는 threshold에서 집계하였다. Ensemble의 구간별 지표와 기준 차량별 AP는 기록되지 않았다."

| 평가 항목 | Weighted HGB | Tuned LightGBM | Ensemble |
|---|---|---|---|
| AP | 0.8610 | 0.8814 | 0.8847 |
| ROC AUC | 0.9915 | 0.9929 | 0.9927 |
| Threshold | 0.9140 | 0.1096 | 0.0358 |
| Precision / Recall | 83.9% / 79.1% | 85.7% / 77.6% | 85.6% / 78.4% |
| F1 | 0.814 | 0.815 | 0.818 |
| TP / FP / FN / TN | 318 / 61 / 84 / 28,811 | 312 / 52 / 90 / 28,820 | 315 / 53 / 87 / 28,819 |
| 0~1초 전 Recall | 96.6% (114/118) | 96.6% (114/118) | — |
| 1~2초 전 Recall | 94.7% (124/131) | 93.9% (123/131) | — |
| 2~3초 전 Recall | 52.3% (80/153) | 49.0% (75/153) | — |
| 구간별 AP (0~1 / 1~2 / 2~3초) | 0.943 / 0.899 / 0.495 | 0.962 / 0.933 / 0.559 | — |
| SDC / non-SDC AP | 0.923 / 0.842 | 0.950 / 0.861 | — |

출처: `results/validation_comparison.json`(앞 두 열), `results/extras.json`의 `final.validation_metrics`(Ensemble). 행 이름은 Table 13(BEV)과 맞췄다.

### Table 14의 세 행 (7.1절)

"HGB (Selected 76)" 행 아래의 빈 세 행에 넣었다.

| 모델 | Pooled AP | F1 | 2~3초 검출 | Val AP | Val F1 |
|---|---|---|---|---|---|
| Weighted HGB (Selected 76) | 0.826 | 0.767 | 273 / 643 | 0.861 | 0.814 |
| Tuned LightGBM (Selected 76) | 0.840 | 0.782 | 323 / 643 | 0.881 | 0.815 |
| Ensemble (Selected 76) | 0.844 | 0.782 | — | 0.885 | 0.818 |

앞 세 열은 Train OOF에서 F1이 최대인 threshold 기준이다(weighted HGB 0.9477, tuned LightGBM 0.1231, ensemble 0.0461). Ensemble의 OOF 구간별 검출은 기록이 없다.

## 3. 본문과 결과 파일의 대조

2026-12-15 버전의 1절, Abstract, 3.2절 끝 두 문단, 3.3~3.7절, 7.1~7.2절에 적힌 파트 A 수치를 결과 파일과 대조했고 틀린 값은 없었다. 확인한 값 가운데 원고 초안에 없던 것은 아래와 같다.

| 본문의 값 | 위치 | 결과 파일의 값 |
|---|---|---|
| 누락 427건 → 492건 | 3.2절 | weighted HGB의 `false_negative` 492 |
| 2~3초 전 273건(42.5%) | 3.2절 | 273 / 643 = 42.46% |
| LightGBM의 변화 −0.005 (−0.012~+0.003) | 3.3절 | `A4 vs A3` −0.00503, CI −0.01199~+0.00298 |
| Seed 평균 0.8851 (−0.003~+0.004) | 3.5절 | 0.88510, CI −0.00261~+0.00358 |
| 음성 30배 0.8785 (−0.011~−0.001) | 3.5절 | 0.87852, CI −0.01093~−0.00139 |
| threshold 0.035808, "3.58%" | 3.5·3.6절 | `final_model.json`의 0.0358082 |
| 오탐 336건 → 246건, 323건 | 7.1절 | tuned LightGBM OOF의 `false_positive` 246, 2~3초 전 323 |

## 4. 맞춰 볼 곳

- **3.7절의 경로**: "저장소의 part_a/common.py"로 적혀 있다. `part-a/tabular-ml` 브랜치가 팀 저장소 main에 합쳐져(2026-12-15 확인, main = 799c63c) 문장 그대로 맞다.
- **Table 4의 검출 칸**: 캡션에 "(총 643건)"이 있지만 Table 7·8·14와 표기를 맞춰 칸에도 "273 / 643"으로 적었다.
- **3.2절과 3.6절의 SDC·일반 차량 AP**: 3.2절의 0.869 / 0.803은 비가중 HGB, 3.6절의 0.873 / 0.810은 weighted HGB의 값이다. 서로 다른 모델의 값이므로 둘 다 맞다.
- **4.2절의 Logistic Regression AP 0.608 → 0.441**: 파트 A가 읽은 팀 baseline 저장값은 0.616 → 0.451이다. 다른 파트의 수치라 손대지 않았다.
- **4절·5절의 "[실험 기록 미확보]"**: 다른 파트의 자리라 그대로 두었다.

## 5. 보고서에 없는 실험과 넣을 문단

`docs/log.md`의 실험을 2026-12-15 팀 문서(PDF)와 대조했다. 1단계 비교, 참조 모델 조정, 탐색, 선택 항목 다섯 가지, Validation 비교 네 번, 누락 분석은 3.3~3.6절에 들어 있다. 입력 구성별 확장 실험(탐색한 LightGBM과 가중치 XGBoost를 Basic 8 · Kinematic 64 · All 99에도 적용, 학습 45회)만 통째로 빠져 있다.

### 넣을 문단 (3.4절, "조정한 세 모델은 … 첫 Validation 후보로 선정하였다." 문단 뒤)

표를 새로 만들면 Table 6~14의 번호가 다시 밀리므로 문단으로만 적는다.

> 76개 feature에서 정한 LightGBM 설정이 다른 입력에서도 유효한지 확인하기 위해 같은 설정과 반복 수를 Table 3의 나머지 세 입력 구성에 그대로 적용하였다. Weighted HGB 대비 pooled AP 차이는 Kinematic 64에서 +0.018(95% CI +0.011~+0.025), All 99에서 +0.013(+0.008~+0.018)으로 Selected 76의 +0.015와 비슷했고, 세 구성 모두 다섯 fold에서 높았다. 반면 Basic 8에서는 −0.008(−0.023~+0.007)로 차이가 확인되지 않았다. 입력마다 설정을 다시 탐색하지는 않았으므로 이는 76개에서 고른 설정을 옮겨 적용한 결과다. 공통 설정에 양성 가중치를 준 XGBoost는 네 구성 어디에서도 weighted HGB보다 높지 않았다(−0.006~−0.000).

출처: `results/stage2_3_report.json`의 `comparisons_vs_a0`, `results/stage2_input_table.csv`. Pooled AP는 weighted HGB 0.500 / 0.706 / 0.826 / 0.826, tuned LightGBM 0.493 / 0.724 / 0.840 / 0.839다(Basic 8 / Kinematic 64 / Selected 76 / All 99). 입력별 weighted HGB의 Precision 이상에서 2~3초 전 검출은 166 → 143, 265 → 277, 273 → 291, 287 → 296건이다(643건 중).

### 넣어도 되는 문장 (3.5절, Table 6 아래 첫 문단 끝)

> Ensemble을 구성한 tuned HGB와 tuned XGBoost를 단독으로 쓸 때의 Validation AP는 각각 0.878과 0.883이었다.

출처: `results/extras.json`의 `validation_ap`. 이 둘은 CI를 계산한 비교가 아니어서 본문의 "네 번"에는 들어가지 않는다.

### 수치만 빠진 것 (넣지 않아도 결론이 같다)

- Train 구간별 AP: weighted HGB 0.901 / 0.865 / 0.497, tuned LightGBM 0.910 / 0.883 / 0.526 (0~1 / 1~2 / 2~3초).
- Tuned LightGBM이 놓친 2~3초 전 양성 352건의 분석: weighted HGB의 370건과 양상이 같다(모델 점수의 ROC AUC 0.959).
- A0 재현 불일치(저장값 0.8265, 다시 돌린 값 0.8256): 보고서의 weighted HGB 값은 다시 돌린 값과 같다.
