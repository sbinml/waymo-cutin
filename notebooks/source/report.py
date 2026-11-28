# %% [markdown]
# # 2~3단계 · 입력 4종 기준표와 약한 구간 분석
# - **2단계**: A0(HistGradientBoosting · balanced)와 1단계에서 AP가 가장 높은 신규 설정 A2(XGBoost · 학습 fold 음성/양성 가중치)를 입력 4종(기본 8 · 움직임 64 · 선택 76 · 전체 99)에 돌린다. 선택 76개는 1단계 예측을 그대로 읽는다. 로지스틱 회귀·랜덤 포레스트·가중치 없는 트리 부스팅은 같은 데이터·fold로 만든 팀 저장소의 baseline 저장값(`Waymo_cut_in_Prediction/results/baseline/metrics_train_cv.json`)을 싣는다.
# - **3단계**: 저장된 예측만 쓴다(학습 없음). 같은 precision에서 남은 시간별 재현율·AP, 진입 2~3초 전 양성의 맞힌/놓친 사례 비교, Waymo 차량과 일반 차량의 차이.
#
# train만 쓴다. `lead_time_s`와 `reference_type`은 학습이 끝난 예측을 나눠 볼 때만 읽는다.

# %% [markdown]
# ## 실행 설정
# **실행** · 저장소의 `.venv`(uv, Python 3.12) 커널을 고르고 위에서 아래로 실행한다. 환경은 저장소 루트에서 `uv venv --python 3.12` 뒤 `uv pip install -r requirements.txt`로 만든다. 팀 저장소(`Waymo_cut_in_Prediction`)는 데이터 로더와 baseline 저장값을 읽기만 한다. 끝난 fold는 `runs/`에 저장되어 다시 실행하면 건너뛴다.

# %%
THREADS = 4          # 1단계와 같게 둔다. 바꾸면 설정 해시가 달라져 다시 학습한다
BOOTSTRAP = 1000
REFERENCE, CHALLENGER = "A0", "A2"   # A2는 1단계(docs/log.md)에서 AP가 가장 높은 신규 설정

import sys
from pathlib import Path

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "common.py").is_file())
sys.path.insert(0, str(ROOT))
import common   # 팀 저장소 위치는 common.TEAM, 데이터셋은 common.DATA_DIR (환경 변수 WAYMO_TEAM_REPO, WAYMO_DATA_DIR로 바꿀 수 있다)

DATA_DIR, RUN_DIR, RESULT_DIR, FIGURE_DIR = common.DATA_DIR, common.RUN_DIR, common.RESULT_DIR, common.FIGURE_DIR
print("팀 저장소", common.TEAM, "· 데이터", DATA_DIR)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

# %%
import json
import os
import platform

import numpy as np
import pandas as pd
from IPython.display import Image, display
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from src.plots import style   # 불러오면 그림 출력이 파일 저장 전용(Agg)으로 바뀐다. 그림은 저장 뒤 Image로 보여 준다
import matplotlib.pyplot as plt

style.configure_plots()
VERSIONS = common.versions()
MACHINE = {"platform": platform.platform(), "processor": platform.processor(), "cpus": os.cpu_count(), "threads": THREADS}
print(VERSIONS, MACHINE)

# %% [markdown]
# ## 입력과 fold
# 1단계에서 저장한 표본별 fold와 같은지 검사한다.

# %%
data = common.load_train(DATA_DIR)
y, groups, lead, ref_type = data.y, data.groups, data.lead, data.ref_type
folds, fold_id = common.make_folds(y, groups)
FOLD_HASH = common.fold_hash(data.ids, fold_id)
common.save_folds(RUN_DIR / "folds_train.npz", data.ids, fold_id, groups)   # 저장된 배정과 다르면 여기서 멈춘다
stage1 = json.loads((RESULT_DIR / "stage1_comparison.json").read_text())
assert stage1["fold_hash"] == FOLD_HASH, "1단계와 fold가 다르다"
print("fold 해시", FOLD_HASH)
print({k: v.shape for k, v in data.X.items()})

# %% [markdown]
# ## 2단계 · 학습 (A0 · A2 × 입력 4종)

# %%
oof, seconds = {}, {}
for fs in common.FEATURE_SETS:
    for label in (REFERENCE, CHALLENGER):
        oof[label, fs], seconds[label, fs], _ = common.run_setting(
            label, data.X[fs], data, fs, folds, FOLD_HASH, RUN_DIR, THREADS, log=lambda m: print(fs, m, flush=True))

# %% [markdown]
# ## 2단계 · 입력 4종 기준표
# 칸의 값은 AP · F1. AP는 5개 fold 예측을 모아 계산한다. F1은 교차검증 예측에서 F1이 가장 높은 임계값 기준이라 실제보다 약간 높다. baseline 줄은 저장값이고, A0·A2 줄은 다시 학습한 값이다. A0는 선택 76개에서만 저장값과 다르다(docs/log.md).

# %%
stored = json.loads(common.BASELINE_METRICS.read_text())["models"]
BASELINE_ROWS = {"logistic": "로지스틱 회귀 (저장값)", "logistic_balanced": "로지스틱 회귀 · 가중치 (저장값)",
                 "random_forest": "랜덤 포레스트 (저장값)", "boosting": "트리 부스팅 (저장값)",
                 "boosting_balanced": "트리 부스팅 · 가중치 (저장값)"}
summary = {(label, fs): common.summarize(y, s, lead, ref_type, folds) for (label, fs), s in oof.items()}
cells = {}
for key, name in BASELINE_ROWS.items():
    cells[name] = {fs: stored[f"{key} · {fs}"]["train_cv_oof"] for fs in common.FEATURE_SETS}
cells["A0 HGB · 가중치 (재현)"] = {fs: summary[REFERENCE, fs] for fs in common.FEATURE_SETS}
cells["A2 XGBoost · 가중치"] = {fs: summary[CHALLENGER, fs] for fs in common.FEATURE_SETS}
board = pd.DataFrame({name: {style.INPUT_NAMES[fs]: f'{m["average_precision"]:.3f} · {m["f1"]:.3f}' for fs, m in row.items()}
                      for name, row in cells.items()}).T
display(board)

detail = pd.DataFrame([{
    "입력": fs, "설정": label, "AP": m["average_precision"], "ROC-AUC": m["roc_auc"],
    "fold AP": " / ".join(f"{v:.3f}" for v in m["fold_ap"]), "F1": m["f1"], "precision": m["precision"],
    "recall": m["recall"], "임계값": m["threshold"], "학습 시간(초)": sum(seconds[label, fs]),
} for (label, fs), m in summary.items()]).set_index(["입력", "설정"])
display(detail.round(4))

# %% [markdown]
# ## 2단계 · 입력별 A2 대 A0 판정과 같은 precision 비교
# 입력마다 그 입력의 재현 A0 precision을 기준으로 삼는다.

# %%
comparisons, early = {}, {}
for fs in common.FEATURE_SETS:
    a0, a2 = oof[REFERENCE, fs], oof[CHALLENGER, fs]
    comparisons[fs] = common.compare(y, a2, a0, groups, folds, repeats=BOOTSTRAP)
    target = summary[REFERENCE, fs]["precision"]
    early[fs] = {label: common.at_precision(y, oof[label, fs], lead, target) for label in (REFERENCE, CHALLENGER)}
    early[fs]["target_precision"] = target
display(pd.DataFrame({style.INPUT_NAMES[fs]: {
    "AP 차이 (A2−A0)": c["delta_ap"], "95% 하한": c["bootstrap"]["ci95"][0], "95% 상한": c["bootstrap"]["ci95"][1],
    "높은 fold 수": c["fold_wins"], "판정": c["verdict"]} for fs, c in comparisons.items()}).T)
rows = []
for fs, e in early.items():
    for label in (REFERENCE, CHALLENGER):
        p = e[label]
        rows.append({"입력": style.INPUT_NAMES[fs], "설정": label, "기준 precision": e["target_precision"],
                     **({"precision": p["precision"], "recall": p["recall"], "잘못 경고": p["false_positive"],
                         "2~3초 탐지": f'{p["early_2_3s_found"]}/{p["early_2_3s_total"]}'} if p else {"precision": "미달"})})
display(pd.DataFrame(rows).set_index(["입력", "설정"]).round(4))

# %% [markdown]
# ## 그림 ① 모델 × 입력 4종 AP

# %%
fig, ax = plt.subplots(figsize=(style.FULL_WIDTH, 5.2))
series = [("로지스틱 회귀 (저장값)", style.MODEL_COLORS["logistic"]),
          ("랜덤 포레스트 (저장값)", style.MODEL_COLORS["random_forest"]),
          ("트리 부스팅 (저장값)", style.MODEL_COLORS["boosting"]),
          ("A0 HGB · 가중치 (재현)", style.MODEL_COLORS["boosting_balanced"]),
          ("A2 XGBoost · 가중치", style.HIGHLIGHT)]
width, x = 0.16, np.arange(len(common.FEATURE_SETS))
for i, (name, color) in enumerate(series):
    values = [cells[name][fs]["average_precision"] for fs in common.FEATURE_SETS]
    bars = ax.bar(x + (i - 2) * width, values, width * 0.92, color=color, label=name)
    if name.startswith(("A0", "A2")):
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=9.5, color=style.INK)
ax.set_xticks(x, [style.INPUT_NAMES[fs] for fs in common.FEATURE_SETS])
ax.set_ylabel("AP (train 5-fold 교차검증)")
ax.set_ylim(0, 1)
ax.set_title("입력 4종에서 모델별 AP")
style.grid_lines(ax)
ax.legend(ncol=3, loc="upper left")
style.note(fig, f"GroupKFold(5, segment_id) · train {len(y):,}건 · 양성 {y.sum():,}건 · '저장값'은 팀 baseline 결과, A0·A2는 다시 학습한 값")
style.save(fig, FIGURE_DIR, "01_model_input_ap")
display(Image(FIGURE_DIR / "01_model_input_ap.png", width=900))

# %% [markdown]
# ## 3단계 · 같은 precision에서 남은 시간별 재현율과 AP (선택 76개)
# 남은 시간 구간별 AP는 그 구간의 양성과 전체 음성으로 계산한다.

# %%
FS = "selected_76"
a0_point, a2_point = early[FS][REFERENCE], early[FS][CHALLENGER]
half = pd.DataFrame({label: {b: f'{v["found"]}/{v["total"]} ({v["recall"]:.3f})' for b, v in p["recall_by_lead_half"].items()}
                     for label, p in ((REFERENCE, a0_point), (CHALLENGER, a2_point))}).T
display(half)
display(pd.DataFrame({label: summary[label, FS]["ap_by_lead_1s"] for label in (REFERENCE, CHALLENGER)}).T.round(4))
display(pd.DataFrame({label: summary[label, FS]["ap_by_reference_type"] for label in (REFERENCE, CHALLENGER)}).T.round(4))

# %% [markdown]
# ## 그림 ③ PR 곡선과 같은 precision에서의 남은 시간별 재현율

# %%
fig, (left, right) = plt.subplots(1, 2, figsize=(style.FULL_WIDTH, 4.8), gridspec_kw={"width_ratios": [1, 1.25]})
colors = {REFERENCE: style.BLUE_DARK, CHALLENGER: style.HIGHLIGHT}
names = {REFERENCE: "A0 HGB · 가중치", CHALLENGER: "A2 XGBoost · 가중치"}
for label in (REFERENCE, CHALLENGER):
    p, r, _ = precision_recall_curve(y, oof[label, FS])
    left.plot(r, p, color=colors[label], lw=1.8, label=f'{names[label]} (AP {summary[label, FS]["average_precision"]:.3f})')
    point = early[FS][label]
    left.scatter(point["recall"], point["precision"], color=colors[label], s=36, zorder=3)
left.axhline(early[FS]["target_precision"], color=style.MUTED, lw=0.8, ls="--")
left.text(0.02, early[FS]["target_precision"] + 0.012, f'A0 precision {early[FS]["target_precision"]:.3f}', fontsize=9.5, color=style.MUTED)
left.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="recall", ylabel="precision", title="PR 곡선 (선택 76개)")
style.grid_lines(left, "both")
left.legend(loc="lower left")
bins = list(a0_point["recall_by_lead_half"])
xb = np.arange(len(bins))
for i, label in enumerate((REFERENCE, CHALLENGER)):
    vals = [early[FS][label]["recall_by_lead_half"][b]["recall"] for b in bins]
    bars = right.bar(xb + (i - 0.5) * 0.38, vals, 0.36, color=colors[label], label=names[label])
    for b, v in zip(bars, vals):
        right.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=9, color=style.INK)
totals = [a0_point["recall_by_lead_half"][b]["total"] for b in bins]
right.set_xticks(xb, [f"{b}\n(n={n})" for b, n in zip(bins, totals)], fontsize=9.5)
right.set(ylim=(0, 1.05), ylabel="재현율", title="같은 precision에서 진입까지 남은 시간별 재현율")
style.grid_lines(right)
right.legend(loc="upper right")
style.note(fig, "점: 재현 A0 precision 이상에서 재현율이 가장 높은 지점 · 남은 시간은 평가에서만 사용")
fig.tight_layout()
style.save(fig, FIGURE_DIR, "03_pr_and_lead_recall")
display(Image(FIGURE_DIR / "03_pr_and_lead_recall.png", width=900))

# %% [markdown]
# ## 3단계 · 진입 2~3초 전 양성: 맞힌 사례와 놓친 사례
# A0의 같은 precision 지점에서 맞힌/놓친 2~3초 전 양성을 나눈다. 주요 feature마다 중앙값과, 한 feature만으로 두 집단을 얼마나 가를 수 있는지를 본다. 분리도는 방향과 무관한 AUC(max(AUC, 1−AUC))로, 0.5면 전혀 못 가르고 1이면 완전히 가른다. 놓친 사례를 음성과도 비교한다. 결론은 "관측한 feature로 두 집단을 구분할 수 있었는가"까지만 낸다.

# %%
X99, names99 = data.X["engineered_99"], data.names["engineered_99"]
KEY_FEATURES = {  # feature: 뜻
    "dvy": "좌우 상대속도",
    "tgt_lat_vel_lane": "차로 기준 좌우 속도",
    "tgt_yaw_rate_5": "방향 변화율(0.5초)",
    "tgt_heading_lane": "차로 대비 방향",
    "own_off": "자기 차로 안 위치",
    "d_ref_lane": "기준 차로까지 거리",
    "time_to_ref_lane": "기준 차로까지 시간",
    "lat": "좌우 거리",
}
early_pos = common.lead_masks(y, lead, common.LEAD_1S)["2-3s"]
threshold = a0_point["threshold"]
hit = early_pos & (oof[REFERENCE, FS] >= threshold)
miss = early_pos & (oof[REFERENCE, FS] < threshold)
neg = y == 0
print(f"2~3초 전 양성 {early_pos.sum()}건 · A0 맞힘 {hit.sum()} · 놓침 {miss.sum()} (임계값 {threshold:.4f})")

def auc_between(a, b):
    v = np.r_[a, b]; t = np.r_[np.ones(len(a)), np.zeros(len(b))]
    ok = np.isfinite(v)
    if not ok.sum() or len(set(t[ok])) < 2:
        return np.nan
    auc = roc_auc_score(t[ok], v[ok])
    return max(auc, 1 - auc)   # 방향과 무관한 분리도

rows = []
for f, meaning in KEY_FEATURES.items():
    v = X99[:, names99.index(f)]
    rows.append({"feature": f, "뜻": meaning,
                 "맞힘 중앙값": np.nanmedian(v[hit]), "놓침 중앙값": np.nanmedian(v[miss]), "음성 중앙값": np.nanmedian(v[neg]),
                 "분리도 맞힘 vs 놓침": auc_between(v[hit], v[miss]), "분리도 놓침 vs 음성": auc_between(v[miss], v[neg]),
                 "결측 맞힘": np.isnan(v[hit]).mean(), "결측 놓침": np.isnan(v[miss]).mean()})
miss_table = pd.DataFrame(rows).set_index("feature")
display(miss_table.round(3))

# 모델 점수 자체로 본 분리: 놓친 2~3초 양성의 점수가 음성 점수 분포의 어디에 있는가
s = oof[REFERENCE, FS]
score_view = {"놓침 점수 중앙값": float(np.median(s[miss])), "맞힘 점수 중앙값": float(np.median(s[hit])),
              "음성 점수 99백분위": float(np.percentile(s[neg], 99)),
              "놓침이 음성 99백분위보다 높은 비율": float((s[miss] > np.percentile(s[neg], 99)).mean()),
              "분리도 놓침 vs 음성 (A0 점수)": float(auc_between(s[miss], s[neg]))}
print(json.dumps(score_view, ensure_ascii=False, indent=1))

# 남은 시간 분포: 놓친 사례가 3초 쪽에 몰렸는가
print(pd.DataFrame({"맞힘": pd.Series(lead[hit]).describe(), "놓침": pd.Series(lead[miss]).describe()}).round(3))

# %% [markdown]
# ## 3단계 · Waymo 차량과 일반 차량
# 기준 차량 종류별로 양성 비율, 양성의 남은 시간 분포, 도로 feature 결측률, 주변 차량 수, 같은 precision 지점에서의 재현율을 본다.

# %%
road_cols = [names99.index(f) for f in data.names["engineered_99"] if f in set(json.loads((DATA_DIR / "feature_names.json").read_text())["X_engineered_road"])]
road_missing_any = np.isnan(X99[:, road_cols]).any(axis=1)
n_near = X99[:, names99.index("n_other_near")]
ref_rows = []
for t in ("waymo_sdc", "other_vehicle"):
    m = ref_type == t
    pos = m & (y == 1)
    pred = oof[REFERENCE, FS] >= threshold
    ref_rows.append({
        "기준 차량": t, "표본": int(m.sum()), "양성": int(pos.sum()), "양성 비율": y[m].mean(),
        "주행 구간 수": len(set(groups[m])),
        "양성 남은 시간 중앙값": float(np.nanmedian(lead[pos])),
        "양성 중 2~3초 비율": float(((lead[pos] > 2.005)).mean()),
        "도로 feature 결측 표본 비율": road_missing_any[m].mean(),
        "주변 차량 수 중앙값": float(np.nanmedian(n_near[m])), "주변 차량 수 평균": float(np.nanmean(n_near[m])),
        "A0 AP": summary[REFERENCE, FS]["ap_by_reference_type"][t], "A2 AP": summary[CHALLENGER, FS]["ap_by_reference_type"][t],
        "A0 재현율(같은 precision)": float(pred[pos].mean()),
        "A0 precision(같은 임계값)": float((pred & m & (y == 1)).sum() / max((pred & m).sum(), 1)),
    })
ref_table = pd.DataFrame(ref_rows).set_index("기준 차량")
display(ref_table.T)

# 양성 비율 차이를 걷어 낸 비교: 같은 양성 비율이면 AP 차이가 남는지 본다.
# 일반 차량 음성을 무작위로 줄여 Waymo 차량의 양성 비율에 맞춘 AP (반복 200회 평균)
rng = np.random.default_rng(common.SEED)
m_o, m_w = ref_type == "other_vehicle", ref_type == "waymo_sdc"
target_rate = y[m_w].mean()
pos_o, neg_o = np.flatnonzero(m_o & (y == 1)), np.flatnonzero(m_o & (y == 0))
n_keep = int(round(len(pos_o) * (1 - target_rate) / target_rate))
if n_keep < len(neg_o):
    aps = [average_precision_score(y[idx], s[idx]) for idx in
           (np.r_[pos_o, rng.choice(neg_o, n_keep, replace=False)] for _ in range(200))]
    print(f"일반 차량 음성을 Waymo 차량 양성 비율({target_rate:.4f})에 맞춘 A0 AP 평균 {np.mean(aps):.4f}")
    REF_RATE_MATCHED_AP = float(np.mean(aps))
else:
    print(f"일반 차량 양성 비율이 이미 Waymo 차량보다 높다 ({y[m_o].mean():.4f} ≥ {target_rate:.4f}) — 맞춤 비교 생략")
    REF_RATE_MATCHED_AP = None

# %% [markdown]
# ## 저장

# %%
out = {
    "stage": "2-3", "fold_hash": FOLD_HASH, "versions": VERSIONS, "machine": MACHINE, "threads": THREADS,
    "reference": REFERENCE, "challenger": CHALLENGER,
    "baseline_table_ap_f1": {name: {fs: {"ap": m["average_precision"], "f1": m["f1"]} for fs, m in row.items()} for name, row in cells.items()},
    "runs": {f"{label} · {fs}": {"metrics": m, "seconds_per_fold": seconds[label, fs]} for (label, fs), m in summary.items()},
    "comparisons_a2_vs_a0": comparisons,
    "at_a0_precision": early,
    "stage3": {
        "feature_set": FS, "threshold_a0": threshold,
        "early_2_3s": {"total": int(early_pos.sum()), "hit": int(hit.sum()), "miss": int(miss.sum())},
        "hit_vs_miss": miss_table.reset_index().to_dict(orient="records"),
        "score_view": score_view,
        "lead_hit_median": float(np.median(lead[hit])), "lead_miss_median": float(np.median(lead[miss])),
        "by_reference_type": ref_table.reset_index().to_dict(orient="records"),
        "other_vehicle_ap_at_waymo_positive_rate": REF_RATE_MATCHED_AP,
    },
    "notes": ["baseline 줄(로지스틱·랜덤 포레스트·트리 부스팅)은 results/baseline 저장값이고 A0·A2는 다시 학습했다. A0는 기본 8·움직임 64·전체 99에서 저장값과 정확히 같고 선택 76에서만 다르다.",
              "F1·precision·recall은 교차검증 예측에서 고른 임계값 기준이라 실제보다 약간 높다."],
}
print("저장:", common.write_json(RESULT_DIR / "stage2_3_report.json", out))
board.to_csv(RESULT_DIR / "stage2_input_table.csv", encoding="utf-8-sig")
print("저장:", RESULT_DIR / "stage2_input_table.csv")
