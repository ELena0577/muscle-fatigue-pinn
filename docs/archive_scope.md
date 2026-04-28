# 公开归档范围说明

## 1. 归档中保留了什么

### 特征工程

- `feature_engineering/coupled_features_v6.py`
- `feature_engineering/point1_upgrade_grouped/coupled_features_v6f_obs_targets.py`
- `feature_engineering/point2_upgrade_grouped/coupled_features_v6i_point2_raw_local_timing.py`
- 对应的特征审计表与审计图

### baseline

- `baseline_xgboost/baseline_regression_v6.py`
- `baseline_xgboost/emg_only_v6/baseline_emg_only_v6.py`
- `late_fusion_baseline/late_fusion_baseline_v6.py`
- 对应的聚合结果、配置记录和可视化结果图

### PINN

- `pinn_model/pinn_baseline_v2m_p132_mean_point3_point2.py`
- `pinn_model/dependencies/pinn_baseline_v2i_point2_raw_thickness.py`
- `pinn_model/code_logic_overview.md`
- `pinn_model/archive_notes/`

## 2. 归档中明确不保留什么

- 原始数据
- 派生数据集
- 逐样本预测 CSV
- 本地实验快照
- 缓存目录与编译产物
- 私有磁盘路径与私有调研入口

## 3. 真实方法依赖链

### XGBoost baseline

- 面向基础 `v6` 特征体系

### late-fusion baseline

- 面向基础 `v6` 特征体系

### PINN 正式主线

- 组合自：
  - point1 正式增强特征
  - point2 正式增强特征
  - point2 厚度建模依赖脚本

## 4. 为什么保留这些版本

- `v6` 是基础耦合特征正式版
- `v6f_obs_targets` 是 point1 的正式增强入口
- `v6i_point2_raw_local_timing` 是 point2 的正式增强入口
- `p132_mean_point3_point2` 是当前最适合公开展示的 PINN 主线

公开版的目标不是穷尽所有历史试验，而是保留一条清晰、可追溯、能支撑论文写作的正式主线。
