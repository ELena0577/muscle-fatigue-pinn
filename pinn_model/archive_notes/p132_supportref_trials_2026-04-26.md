# P132 support-reference 厚度结构增强试验记录（2026-04-26）

## 1. 试验动机

基于本轮调研意见，尝试一种不同于纯参数微调的低风险结构增强：

- 不改主预测 trunk
- 不改 support conditioner
- 不新增相位状态或更强 prior
- 只尝试把厚度信息改成“相对于 support 低疲劳基线的偏移表征”后，再送入 Point2 相关路径

核心假设：

- `Point2` 的问题不一定是机理错，而可能是“绝对厚度”带入了被试间测点/姿态/基值差异
- 如果改成 support-reference 后的厚度偏移，可能提升厚度分支的信噪比

## 2. 参照版本

当前正式最优纯 `P132`：

- `p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel`
- `MAE=0.153528`
- `R2=0.579486`
- `Spearman=0.767419`
- `tail-MAE=0.219258`

## 3. 试验版本一：supportref

配置名：

- `p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_supportref`

实现方式：

- 计算 support reps 的厚度参考向量
- 将当前回合厚度转为 support-reference 后的厚度表征
- 该表征进入整条 Point2 厚度生成支路：
  - `swell / thick_amp / rise`
  - `thick_delta`
  - `thick_confidence / force gate` 所用 shift 也改为 support-reference 形式

结果：

- `MAE=0.156124`
- `R2=0.563371`
- `Spearman=0.761805`
- `tail-MAE=0.222054`

结论：

- 全局和尾段都比正式最优版更差
- 说明把 support-reference 直接送进整条厚度生成支路过于激进

## 4. 试验版本二：supportref_auxonly

配置名：

- `p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_supportref_auxonly`

实现方式：

- 同样构造 support-reference 厚度表征
- 但只送入更保守的辅助路径：
  - `thick_delta`
  - `thick_pred gate`
  - `thick_confidence / force gate` 相关 shift
- 不再改 `swell / thick_amp / rise` 主厚度生成器

结果：

- `MAE=0.155962`
- `R2=0.562468`
- `Spearman=0.761415`
- `tail-MAE=0.222382`

结论：

- 比 `supportref` 略稳一些
- 但依然明显弱于当前正式最优版
- 说明即使只把 support-reference 用在辅助路径，也没有带来可用收益

## 5. 总结判断

截至目前，这条“support-reference 厚度结构增强”路线已经做了两种层级：

1. `supportref`
   - 改整条 Point2 厚度支路
2. `supportref_auxonly`
   - 只改辅助 / gate 路径

两者都没有超过正式最优版，且没有出现“尾段改善但全局持平”的可保留形态，而是整体回退。

因此当前可以比较明确地判断：

- support-reference 这条路线在当前数据和当前纯 `P132` 结构下，没有形成有效增益
- 继续沿这条线做细化微调，优先级已经很低

## 6. 当前最稳结论

截至 2026-04-26：

- 纯 `P132` 最优版仍然是：
  - `p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel`
- 之后若继续探索，应避免再重复：
  - 纯参数微调
  - support-reference 厚度残差化
  - support-reference aux-only 厚度辅助化
