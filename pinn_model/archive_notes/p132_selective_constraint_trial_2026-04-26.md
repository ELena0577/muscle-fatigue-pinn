# P132 selective-constraint trial note

## Purpose

This note records one targeted trial that reduced the effective weights of point2 and point3 reliability-sensitive constraints, in order to test whether a lighter mechanism penalty would improve the public P132 mainline.

## Trial variant

- Variant name:
  - `p132_mean_point3_obsratio_asym_point2_supportgen_dyn_actcouple_lite_p3rel_selectiveconstraint`

## Key changes

- Reduced point3 loss weight
- Reduced thick-active loss weight
- Reduced thick-rise loss weight
- Lowered reliability floors
- Slightly increased reliability exponents

## Result

- `MAE = 0.154918`
- `R2 = 0.563680`
- `Spearman = 0.760434`
- `High-fatigue tail MAE = 0.218945`

## Conclusion

This selective relaxation slightly improved the tail error but weakened the overall global metrics.
It was therefore not retained as the public mainline.
