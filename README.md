# 骨骼肌疲劳连续预测 PINN 公开归档

本仓库用于公开留档“基于多模态传感的骨骼肌弯举疲劳连续预测”项目的核心代码、聚合结果和方法说明。

为保护研究数据与受试者信息，本仓库不包含任何原始数据、派生数据集、逐样本预测明细或本地私有路径。

## 目录结构

- `feature_engineering/`
  - 多模态耦合特征工程主线
  - `point1` 与 `point2` 的正式增强版特征脚本
  - 特征审计表、相关图和轨迹图
- `baseline_xgboost/`
  - XGBoost LOSO 回归 baseline
  - 汇总指标、特征重要性和结果图
- `late_fusion_baseline/`
  - A/B/C 三分支 late-fusion baseline
  - 配置筛选记录、官方结果图和总结
- `pinn_model/`
  - 正式 PINN 主线模型
  - point2 厚度建模依赖
  - 代码逻辑说明和关键试验留档
- `docs/`
  - 公开归档边界、依赖链和使用说明

## 方法主线

### 1. 特征工程

- 基础耦合特征正式版：`v6`
- point1 正式增强版：`v6f_obs_targets`
- point2 正式增强版：`v6i_point2_raw_local_timing`

### 2. Baseline

- XGBoost baseline 使用基础 `v6` 特征体系
- late-fusion baseline 也使用基础 `v6` 特征体系

### 3. PINN 正式主线

- 当前公开主线：`p132_mean_point3_point2`
- 机制构成：
  - P1：支持集驱动的个体条件化
  - P3：激活-输出异常关系一致性约束
  - P2：厚度相关观测与动力学约束

## 当前代表性结果

- XGBoost baseline
  - `MAE = 0.148488`
  - `R2 = 0.596183`
  - `Spearman = 0.770465`
- Late-fusion baseline
  - `MAE = 0.165058`
  - `R2 = 0.527309`
  - `Spearman = 0.734454`
- PINN P132 主线
  - `MAE = 0.153528`
  - `R2 = 0.579486`
  - `Spearman = 0.767419`
  - `High-fatigue tail MAE = 0.219258`

## 公开边界

本仓库明确不包含以下内容：

- 原始采集数据
- 任意派生数据集文件
- 任意逐样本预测明细
- 任意本地试验快照
- 私有工程路径和仅用于本地调试的缓存文件

## 使用说明

这个归档仓库更适合以下用途：

- 查看项目的方法结构
- 复核正式主线代码
- 阅读结果和留档说明
- 作为论文写作和后续扩展的代码依据

如果需要在本地复现实验，请自行准备私有数据，并按脚本注释或环境变量约定在本地接入。
