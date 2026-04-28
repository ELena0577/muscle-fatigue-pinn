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
  - 最终采用的纯 PINN P132 正式主线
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
- late-fusion baseline 使用基础 `v6` 特征体系

### 3. 最终采用的 PINN 主线

- 本项目最终采用的正式版本是最优 132 版：`p132_mean_point3_point2`
- 机制构成：
  - P1：支持集驱动的个体条件化
  - P3：激活-输出异常关系一致性约束
  - P2：厚度相关观测与动力学约束

## 代表性结果

### 1. 基线模型结果

- EMG-only baseline
  - `MAE = 0.200060`
  - `R2 = 0.320588`
  - `Spearman = 0.583627`
- XGBoost full-feature baseline
  - `MAE = 0.148488`
  - `R2 = 0.596183`
  - `Spearman = 0.770465`
- Late-fusion baseline
  - `MAE = 0.165058`
  - `R2 = 0.527309`
  - `Spearman = 0.734454`

### 2. 最终采用的纯 PINN 主线结果

- PINN P132 pure-mechanism mainline
  - `MAE = 0.153528`
  - `R2 = 0.579486`
  - `Spearman = 0.767419`
  - `High-fatigue tail MAE = 0.219258`

### 3. 结果解读

- 上述 P132 结果对应的是本项目最终采用的正式版本。
- EMG-only baseline 明显弱于多模态 baseline 和最终 132 版，这说明仅靠 A 分支 EMG 特征不足以支撑当前任务的最佳性能。
- 在当前这批小样本、强手工特征设置下，full-feature XGBoost baseline 的全局指标略高于纯 P132 主线，这说明纯机理主线已经接近强 baseline，但尚未在全局指标上全面超过它。
- 纯 P132 主线相较于 late-fusion baseline 仍有明确提升，因此它在机理建模上是有效的，只是不能被误写成“已经全面优于 strongest baseline”。
- 项目中的其他结构或 hybrid 变体属于探索性实验，不作为最终定版替代当前最优 132 版。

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
- 复核正式特征工程主线
- 阅读最终采用的最优 132 版代码与结果
- 作为论文写作和后续扩展的代码依据

如果需要在本地复现实验，请自行准备私有数据，并按脚本注释或环境变量约定在本地接入。
