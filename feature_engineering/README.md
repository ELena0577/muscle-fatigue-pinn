# 特征工程模块

## 模块作用

该目录保存正式建模所依赖的多模态耦合特征工程脚本，以及对应的审计输出。

## 主线脚本

- `coupled_features_v6.py`
  - 基础 `v6` 耦合特征正式版
  - 供 XGBoost baseline 与 late-fusion baseline 使用
- `point1_upgrade_grouped/coupled_features_v6f_obs_targets.py`
  - point1 正式增强版
  - 为 PINN 提供更适合观测约束的目标量
- `point2_upgrade_grouped/coupled_features_v6i_point2_raw_local_timing.py`
  - point2 正式增强版
  - 补充厚度相关的局部时序与动力学特征

## 审计输出

- `audits/coupled_feature_audit_v6.csv`
- `audits/coupled_features_audit_v6.png`
- `audits/coupled_feature_corr_v6.png`
- `audits/coupled_trial_trajectories_v6.png`
- `audits/point1/coupled_feature_audit_v6f_obs_targets.csv`
- `audits/point2/point2_raw_local_timing_feature_audit.csv`
- `audits/point2/point2_raw_local_timing_feature_corr.png`
- `audits/point2/point2_raw_local_timing_feature_trajectories.png`

## 与下游模型的对应关系

- XGBoost baseline：使用基础 `v6`
- late-fusion baseline：使用基础 `v6`
- PINN 正式主线：联合使用 point1 与 point2 的正式增强特征

## 公开说明

本目录只保留脚本、审计表和审计图，不公开任何数据集与中间数据文件。
