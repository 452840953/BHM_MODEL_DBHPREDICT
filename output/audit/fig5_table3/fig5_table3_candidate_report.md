# Fig.5 / Table 3 Candidate Audit

## Paper Target Values

- `gamma` = `0.2762`
- `eta_mu` = `10.2374`
- `eta_sd` = `1.2445`
- `sigma_0` = `4.8109`
- `alpha` = `-0.2216`
- `rho1` = `1.3506`
- `rho2` = `-0.4599`
- `m` = `0.2862`

## Best Unique Match

- Summary: `G:/wood/2030/code_clean/output/weights/2026-07-10/bayes_models/full/summary_full_model.csv`
- Trace: `G:/wood/2030/code_clean/output/weights/2026-07-10/bayes_models/full/trace_full_model.nc`
- Mean relative absolute error: `0.186089`
- Sum relative absolute error: `1.488711`
- Duplicate copies in project: `3`

### Parameter-by-Parameter Differences

- `gamma`: candidate=`0.326000`, paper=`0.276200`, abs_error=`0.049800`, rel_abs_error=`0.180304`
- `eta_mu`: candidate=`6.750000`, paper=`10.237400`, abs_error=`3.487400`, rel_abs_error=`0.340653`
- `eta_sd`: candidate=`1.745000`, paper=`1.244500`, abs_error=`0.500500`, rel_abs_error=`0.402170`
- `sigma_0`: candidate=`4.648000`, paper=`4.810900`, abs_error=`0.162900`, rel_abs_error=`0.033861`
- `alpha`: candidate=`-0.210000`, paper=`-0.221600`, abs_error=`0.011600`, rel_abs_error=`0.052347`
- `rho1`: candidate=`1.291000`, paper=`1.350600`, abs_error=`0.059600`, rel_abs_error=`0.044129`
- `rho2`: candidate=`-0.397000`, paper=`-0.459900`, abs_error=`0.062900`, rel_abs_error=`0.136769`
- `m`: candidate=`0.371625`, paper=`0.286200`, abs_error=`0.085425`, rel_abs_error=`0.298480`

## Top Unique Candidates

1. `G:/wood/2030/code_clean/output/weights/2026-07-10/bayes_models/full/summary_full_model.csv` | mean_rel_abs_error=`0.186089` | duplicate_count=`3`
2. `G:/wood/2030/code_clean/output/weights/2026-07-10/bayes_models/alpha/summary_full_model.csv` | mean_rel_abs_error=`0.602524` | duplicate_count=`4`
3. `G:/wood/2030/code_clean/output/weights/2026-07-10/bayes_models/init/summary_full_model.csv` | mean_rel_abs_error=`0.854646` | duplicate_count=`4`

## Notes

- Ranking is based on the eight Table 3 parameters: `gamma`, `eta_mu`, `eta_sd`, `sigma_0`, `alpha`, `rho1`, `rho2`, `m`.
- If a summary does not expose all eight parameters, it is marked incomplete and ranked behind complete candidates.
- `m` is pooled as the mean of all `m[i]` rows when the summary stores tree-specific `m` values.
- `trace_full_model.nc` files are scanned alongside each summary and reported with path, size, and SHA-256 hash.

