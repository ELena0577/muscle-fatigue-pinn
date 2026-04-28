# XGBoost Baseline

## 模块作用

该目录保存 Stage-1 的 XGBoost LOSO 回归 baseline，用作纯特征驱动的基准线。

## 主脚本

- `baseline_regression_v6.py`

## 对照子目录

- `emg_only_v6/`
  - 仅使用 EMG A 分支特征的单模态 baseline
  - 用于验证多模态与后续 PINN 约束是否带来真实增益

## 已保留结果

- `results/baseline_summary_v6.txt`
- `results/baseline_feature_importance_v6.csv`
- `results/baseline_loso_results_v6.png`
- `results/baseline_cleaning_clip_counts_v6.csv`

## 当前代表性指标

- EMG-only baseline
  - `MAE = 0.200060`
  - `R2 = 0.320588`
  - `Spearman = 0.583627`
- Full-feature XGBoost baseline
  - `MAE = 0.148488`
  - `R2 = 0.596183`
  - `Spearman = 0.770465`

## 公开说明

该目录只保留聚合指标和结果图，不保留逐样本预测明细。
