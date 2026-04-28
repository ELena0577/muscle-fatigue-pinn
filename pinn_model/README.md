# PINN 模型模块

## 模块作用

该目录保存当前公开归档中保留的纯 PINN P132 主线，以及 point2 厚度建模依赖和关键试验留档。

## 主脚本与依赖

- 主脚本：`pinn_baseline_v2m_p132_mean_point3_point2.py`
- 依赖脚本：`dependencies/pinn_baseline_v2i_point2_raw_thickness.py`

## P132 的含义

- P1：支持集驱动的个体条件化
- P3：激活-输出异常关系一致性约束
- P2：厚度相关观测与动力学约束

## 已保留结果

- `results/p132_best_summary.txt`
- `results/p132_best_results.png`
- `code_logic_overview.md`
- `archive_notes/`

## 当前公开归档中的代表性指标

- `MAE = 0.153528`
- `R2 = 0.579486`
- `Spearman = 0.767419`
- `High-fatigue tail MAE = 0.219258`

## 结果定位说明

- 这些指标对应的是本项目最终采用的最优 132 正式版。
- 它们优于当前公开归档中的 late-fusion baseline，但全局指标略低于 full-feature XGBoost baseline。
- 项目中的其他结构或 hybrid 变体仅作为探索性实验保留，不替代当前最终采用的 132 正式版。

## 公开说明

这个模块保留的是最终采用的最优 132 正式版，不包含私有数据入口和逐样本预测明细。
