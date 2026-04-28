# Late-Fusion Baseline

## 模块作用

该目录保存 A/B/C 三分支的 late-fusion baseline，用作结构化多模态融合的基线模型。

## 主脚本

- `late_fusion_baseline_v6.py`

## 分支含义

- A 分支：EMG 主导特征
- B 分支：力学与控制稳定性特征
- C 分支：效率、相位与跨模态机制特征

## 已保留结果

- `results/late_fusion_official_v6_summary.txt`
- `results/late_fusion_official_v6_results.png`
- `results/late_fusion_official_v6_config.json`
- `results/late_fusion_config_screening_v6.csv`

## 当前代表性指标

- `MAE = 0.165058`
- `R2 = 0.527309`
- `Spearman = 0.734454`

## 公开说明

该目录保留的是正式 late-fusion 基线的聚合结果和配置记录，不包含任何私有数据入口。
