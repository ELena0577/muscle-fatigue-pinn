# 2026-04-23 纯 P132 机理改进尝试记录

## 背景

本轮不沿 `baseline + PINN` 路线继续推，而是严格回到原最优纯 `P132` 版本：

- 基线版本：
  `p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel`

该版本指标为：

- `GLOBAL_MAE = 0.153528`
- `GLOBAL_R2 = 0.579486`
- `GLOBAL_SPEARMAN = 0.767419`
- `HIGH_FATIGUE_MAE = 0.219258`

目标是基于近期调研和老师强调的机理点，在**不引入 external baseline** 的前提下，对纯 `P132` 做更物理的升级。

---

## 尝试 1：shared fatigue state + phase-specific residual state

### 机理动机

老师明确指出：

- 上升段和下降段的 `tau` 从生物力学上不应强行由同一组状态完全表达
- 更合理的是“共享主疲劳状态 + 相位特异残差状态”

因此实现了一版：

- 共享主疲劳状态 `f_hat`
- 再额外学习 `f_conc_eff / f_ecc_eff`
- 让 `tau_conc` 与 `tau_ecc` 不再共用完全相同的 `capacity = 1 - f_hat`

### 配置名

- `p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_phasefatigue`

### 结果

- `GLOBAL_MAE = 0.154347`
- `GLOBAL_R2 = 0.568941`
- `GLOBAL_SPEARMAN = 0.764320`
- `HIGH_FATIGUE_MAE = 0.226093`

### 结论

- 整体变差
- 尾段也变差
- 说明“相位残差状态”这个想法本身有机理意义，但在当前数据量和特征质量下，自由度太高，破坏了原最优版主干稳定性

---

## 尝试 2：phase asymmetry with stronger prior

### 机理动机

第一版失败后，没有继续放宽自由度，而是反过来加强先验：

- 不再让向心/离心残差完全独立
- 强制相位差异沿“向心更吃疲劳、离心相对保留”的方向作用

本质上是把 phase residual 改成了一个更强先验的非对称单因子。

### 配置名

- `p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_phasefatigue_asymprior`

### 结果

- `GLOBAL_MAE = 0.156089`
- `GLOBAL_R2 = 0.561242`
- `GLOBAL_SPEARMAN = 0.758958`
- `HIGH_FATIGUE_MAE = 0.223866`

### 结论

- 比自由双残差版更差
- 说明当前数据并不支持把“向心更疲劳、离心更保留”这个方向直接硬编码进容量状态表达
- 这类相位不对称更适合作为解释框架或更高质量长度/速度变量齐全后的下一阶段模型，而不是当前纯回合特征版直接上

---

## 尝试 3：厚度激活的 length/velocity trust gate

### 机理动机

调研中最稳定的结论之一是：

- thickness-based activation 在中段近等长、低速度条件下最可信
- 高动态段里，厚度更容易混入速度、角度、绑带预紧等伪差

因此没有再去改疲劳状态，而是只改厚度激活可信度：

- 让 `a_thick` 的有效贡献在中段 / 低速度条件下更强
- 在高动态阶段自动降权

### 配置名

- `p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_thicklv`

### 结果

- `GLOBAL_MAE = 0.154551`
- `GLOBAL_R2 = 0.567596`
- `GLOBAL_SPEARMAN = 0.761391`
- `HIGH_FATIGUE_MAE = 0.218880`

### 结论

- 整体仍未超过原最优版
- 但高疲劳尾段 `0.218880` 略优于原最优版 `0.219258`
- 说明“厚度在低速度 / 中段更可信”这个机理方向不是错的，只是当前增益主要体现在尾段，尚不足以带来整体突破

---

## 总结判断

本轮三版都没有超过原最优纯 `P132`：

- 原最优版：
  `MAE 0.153528 / R2 0.579486 / rho 0.767419 / tail 0.219258`
- phasefatigue：
  `0.154347 / 0.568941 / 0.764320 / 0.226093`
- phasefatigue_asymprior：
  `0.156089 / 0.561242 / 0.758958 / 0.223866`
- thicklv：
  `0.154551 / 0.567596 / 0.761391 / 0.218880`

### 当前最重要的结论

1. `相位残差状态` 这条思路机理上成立，但在当前回合级特征和 LOSO 小样本设定下，自由度过高，纯 `P132` 很难稳定吃下。
2. `恢复率 R 固定` 与 `phase asymmetry hard prior` 这类更“硬”的生理先验，并没有在当前数据条件下自动转化为泛化收益。
3. `厚度 length/velocity trust gate` 是这轮里最值得保留的负结果：
   它没有提升整体，但尾段略优，说明厚度机理的确更适合在中段/低速条件下表达，只是目前还缺更直接的长度/速度量支撑。

---

## 下一步建议

若继续坚持纯 `P132` 主线，不建议再在当前这三条线上盲目调参。更合理的下一步是：

1. 先补更直接的角度到长度/速度代理，而不是只靠 `omega_mean_*` 和 `phase_frac_*` 代理。
2. 或把本轮 `thicklv` 的思路保留为后续更高质量长度/速度变量接入时的结构模板。
3. 在向老师汇报时，可以把这轮定义为：
   “三组机理增强尝试已完成，均未超过原最优纯 P132，其中 thickness length/velocity trust 在尾段有轻微积极信号，但整体仍不如原版，说明当前数据下最优纯 P132 已较接近局部最优。”
