# EMG-only Baseline v6

## 模块作用

该目录保存“仅使用 EMG 特征、不引入 PINN 约束”的正式对照实验，用于回答单模态 EMG 在当前任务中的能力上限，以及多模态与后续 PINN 约束是否带来额外增益。

## 主脚本

- `baseline_emg_only_v6.py`

## 特征设置

采用与正式 late-fusion A 分支一致的 3 个 EMG 特征：

- `emg_rms_norm`
- `emg_mnf`
- `emg_mdf_mid`

## 已保留结果

- `results/baseline_emg_only_v6_summary.txt`
- `results/baseline_emg_only_v6_feature_importance.csv`
- `results/baseline_emg_only_v6_cleaning_clip_counts.csv`
- `results/baseline_emg_only_v6_results.png`

## 代表性指标

- `MAE = 0.200060`
- `R2 = 0.320588`
- `Spearman = 0.583627`

## 对照意义

- 它明显弱于 full-feature XGBoost baseline。
- 它也明显弱于当前公开归档中的 pure P132 主线。
- 因此，这条对照线可以直接支持“多模态增益是客观存在的”这一点。

## 公开说明

该目录只保留聚合结果，不保留逐样本预测明细。
