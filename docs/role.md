모델 개발 역할 분담 및 실험 규칙

데이터는 src/dataset.py의 load_dataset()으로 불러올 수 있습니다. 아래 4개 파트로 역할을 나누어 진행하려고 하니 확인 후 희망하는 파트를 말씀해 주세요.

파트별 내용 및 비교 기준(train 교차검증)
파트 A (전통 ML) 로지스틱 회귀, 랜덤 포레스트, XGBoost/LightGBM (scripts/train_baseline.py 참고, 비교 기준 AP 0.828)
파트 B (MLP / DNN) feature 8개, 76개, 99개 기반 신경망 학습 및 결측치 처리·정규화 실험 (비교 기준 트리 부스팅 점수)
파트 C (GRU / LSTM / TCN) 과거 1초 시계열 sequence(11시점 × 2대 × 7개 값) 학습. Waymo 차량의 크기가 고정되어 있으므로 기준 차량의 길이·너비 채널(5, 6번)은 제외하고 사용해야 합니다. (비교 기준 움직임 feature 64개 트리 부스팅 AP 0.707)
파트 D (BEV-CNN / GNN) 위에서 본 도로 이미지 bev()(5채널 × 48 × 96) 학습 (비교 기준 feature 99개 트리 부스팅 AP 0.827)

공통 실험 규칙
하이퍼파라미터 튜닝과 모델 비교는 train 내부의 5-fold 교차검증으로만 진행합니다. 교차검증은 반드시 주행 구간(segment_id) 단위로 나누어야 합니다.
validation은 최종 후보 모델을 고를 때만 사용하고, test는 모든 실험이 끝난 뒤 마지막에 한 번만 평가합니다.
samples.csv의 미래 정보(auto_label, entry_*, lead_time_s)는 모델 입력으로 사용하지 않습니다.
양성 비율이 1.36%로 낮으므로 평가 지표는 AP(PR-AUC)와 F1을 기준으로 비교합니다.
dataset_build.ipynb는 실행 시 전체 데이터셋이 덮어써지므로 열람만 해 주세요.
코드 작업은 각자 브랜치에서 진행한 뒤 Pull Request로 병합합니다.
