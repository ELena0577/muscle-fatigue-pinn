# 仓库导航

## 建议阅读顺序

1. 先看顶层 `README.md`
2. 再看 `docs/archive_scope.md`
3. 然后按下面顺序进入模块：
   - `feature_engineering/`
   - `baseline_xgboost/`
   - `late_fusion_baseline/`
   - `pinn_model/`

## 目录说明

### `feature_engineering/`

- 作用：多模态耦合特征工程主线
- 先看：
  - `coupled_features_v6.py`
  - `point1_upgrade_grouped/coupled_features_v6f_obs_targets.py`
  - `point2_upgrade_grouped/coupled_features_v6i_point2_raw_local_timing.py`

### `baseline_xgboost/`

- 作用：Stage-1 纯特征驱动 baseline
- 先看：
  - `baseline_regression_v6.py`
  - `results/baseline_summary_v6.txt`
  - `emg_only_v6/README.md`

### `late_fusion_baseline/`

- 作用：结构化多分支融合 baseline
- 先看：
  - `late_fusion_baseline_v6.py`
  - `results/late_fusion_official_v6_summary.txt`

### `pinn_model/`

- 作用：最终采用的最优 132 正式版
- 先看：
  - `pinn_baseline_v2m_p132_mean_point3_point2.py`
  - `dependencies/pinn_baseline_v2i_point2_raw_thickness.py`
  - `code_logic_overview.md`
  - `results/p132_best_summary.txt`

## 命名规则说明

- `v6`：基础正式耦合特征版本
- `v6f`：point1 正式增强版
- `v6i`：point2 正式增强版
- `p132`：P1 + P3 + P2 的最终采用正式主线组合

## 公开版原则

- 保留正式主线，不堆积全部历史试验
- 保留聚合结果，不公开逐样本预测
- 保留方法说明，不公开私有数据入口
- 明确区分“最终采用的 132 正式版”和“项目中的其他探索性实验变体”
