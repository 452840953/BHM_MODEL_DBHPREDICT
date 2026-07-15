# Fig.4a Heatmap Source Audit

## Conclusion

- Available notebook code shows that the Fig.4a-style heatmap was generated from `tree_residuals_timeseries.csv` by computing ACF/PACF in memory, not by loading `tree_ring_lag_correlation (1).csv`.
- The persisted file `tree_ring_lag_correlation (1).csv` is therefore not the matrix source used by the notebook heatmap cell.
- The project currently contains the residual time series, ARIMA summary tables, and the exported heatmap image `下载.png`, but it does not contain a saved ACF/PACF matrix CSV that exactly preserves the notebook heatmap input matrix.

## Source Files

- Residual series input: `G:/wood/2030/oldcode/2030/new/arima/tree_residuals_timeseries.csv`
- ARIMA model-selection table: `G:/wood/2030/oldcode/2030/new/arima/arima_model_selection_results (4).csv`
- Autocorrelation summary table: `G:/wood/2030/oldcode/2030/new/arima/tree_growth_autocorrelation_summary (2).csv`
- Lag-correlation CSV found in folder: `G:/wood/2030/oldcode/2030/new/arima/tree_ring_lag_correlation (1).csv`
- Exported heatmap image found in folder: `G:/wood/2030/oldcode/2030/new/arima/下载.png`

## Notebook Evidence

### `G:/wood/2030/sidisong.ipynb` cell `1`

- Output types: `display_data`
- Has embedded image output: `True`

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取数据
df = pd.read_csv("/content/grow_result.csv")

# 创建透视表：行为模型，列为样本，值为 R2
pivot_df = df.pivot(index="Model", columns="Sample", values="R2")

# 计算每一行（每个模型）的平均 R²，并添加为新列
pivot_df["Mean $R^2$"] = pivot_df.mean(axis=1)

# 重新排序列：将 “Mean R²” 放在最后一列
cols = [col for col in pivot_df.columns if col != "Mean $R^2$"] + ["Mean $R^2$"]
pivot_df = pivot_df[cols]

# 设置画布大小（根据模型和样本数调整）
plt.figure(figsize=(22, 5))

# 绘制热图
sns.heatmap(
    pivot_df,
    cmap="YlGnBu",
    linewidths=0.5,
    linecolor='gray',
    annot=True,
    fmt=".3f",
    cbar_kws={"label": "$R^2$ Value"},
    vmin=0.9,
    vmax=1.0,
    annot_kws={"fontsize": 14},
)

# 美化图
plt.title("Heatmap of $R^2$ values by Model and Tree (with Mean $R^2$)", fontsize=18)
plt.xlabel("Sample", fontsize=18)
plt.ylabel("Growth Equation", fontsize=18)
plt.xticks(rotation=90,fontsize=18)
plt.yticks(fontsize=20)

# 保存图像
plt.tight_layout()
plt.savefig("R2_heatmap_with_mean.png", dpi=300)
plt.savefig("R2_heatmap_with_mean.eps", format="eps", bbox_inches="tight")
plt.show()
```

### `G:/wood/2030/sidisong.ipynb` cell `32`

- Output types: `display_data`
- Has embedded image output: `False`

```python
import pandas as pd
import numpy as np
import pymc as pm
import arviz as az
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error
import os
import json
from google.colab import files  # 如果不是colab可删掉这行
from statsmodels.tsa.stattools import acf
# 读取数据
df = pd.read_csv("/content/long_data_for_tree.csv")
df = df.dropna(subset=["Diameter"])
df["Sample_idx"] = pd.Categorical(df["Sample"]).codes
unique_samples = df["Sample"].unique()
def estimate_beta_params(mean, var):
    alpha = ((1 - mean) / var - 1 / mean) * mean ** 2
    beta = alpha * (1 / mean - 1)
    return alpha, beta
# 创建目录
os.makedirs("trace_stepwise", exist_ok=True)

# 全局结果
full_trace_summary = []
stepwise_results = []
all_extended_results = []

# 遍历每棵验证树
for val_sample in unique_samples:
    print(f"\n🔍 验证样本: {val_sample}")

    train_df = df[df["Sample"] != val_sample].copy()
    val_df = df[df["Sample"] == val_sample].copy().sort_values(by="Time")
    t_obs = val_df["Time"].values
    y_obs = val_df["Diameter"].values

    # 建群体固定效应模型
    train_df["Sample_idx"] = pd.Categorical(train_df["Sample"]).codes
    train_time = train_df["Time"].values
    train_diameter = train_df["Diameter"].values
    train_sample_idx = train_df["Sample_idx"].values

    with pm.Model() as base_model:
        gamma = pm.HalfNormal("gamma", sigma=0.2)
        eta_mu = pm.HalfNormal("eta_mu", sigma=1.0)
        eta_sd = pm.HalfNormal("eta_sd", sigma=1.0)
        eta = pm.Normal("eta", mu=eta_mu, sigma=eta_sd, shape=train_df["Sample_idx"].nunique())

        # m_mu = pm.Normal("m_mu", mu=0.5, sigma=0.5)
        # m_sd = pm.HalfNormal("m_sd", sigma=0.5)
        # m_raw = pm.Normal("m_raw", mu=m_mu, sigma=m_sd, shape=train_df["Sample_idx"].nunique())
        # m = pm.Deterministic("m", pm.math.sigmoid(m_raw))
        m = pm.Beta("m", alpha=2, beta=2, shape=train_df["Sample_idx"].nunique())  # 将 m 限制在 (0,1)，符合生物学解释

        def vb_func(t, eta, gamma, m):
            return (eta / gamma)**(1/(1-m)) * (1 - pm.math.exp(-gamma*(1-m)*t))**(1/(1-m))

        mu = vb_func(train_time, eta[train_sample_idx], gamma, m[train_sample_idx])
        # sigma = pm.HalfNormal("sigma", sigma=1.0)

        # === 🔥这里是异方差性处理，随时间变化===
        sigma_0 = pm.HalfNormal("sigma_0", sigma=1.0)    # 基础噪声
        alpha = pm.HalfNormal("alpha", sigma=1.0)         # 时间变化项的系数
        sigma = sigma_0 + alpha * train_time              # sigma随着train_time线性增长

        rho1 = pm.Normal("rho1", mu=0.335, sigma=0.191)
        rho2 = pm.Normal("rho2", mu=-0.053, sigma=0.248)

        mu_ar2 = pm.Deterministic(
            "mu_ar2",
            pm.math.concatenate([
                mu[:2],  # 前两个点用原始预测
                mu[2:] + rho1 * (train_diameter[1:-1] - mu[1:-1]) + rho2 * (train_diameter[:-2] - mu[:-2])  # 从第3个点起修正
            ])
        )

        y_obs_ = pm.Normal("y_obs", mu=mu_ar2, sigma=sigma, observed=train_diameter)

        trace_base = pm.sample(1000, tune=3000, chains=4, target_accept=0.99,return_inferenced
```

### `G:/wood/2030/sidisong.ipynb` cell `59`

- Output types: `stream`
- Has embedded image output: `False`

```python
import pandas as pd
import numpy as np

# 获取后验参数样本
posterior = trace.posterior
n_draws = 300  # 采样次数控制精度
eta_samples = posterior["eta"].stack(sample=("chain", "draw")).values[:, :n_draws]
m_samples = posterior["m"].stack(sample=("chain", "draw")).values[:, :n_draws]
gamma_samples = posterior["gamma"].stack(sample=("chain", "draw")).values[:n_draws]


# 残差存储字典：键是 EB2 标签，值是 {time: residual}
residual_dict = {}

sample_ids = np.unique(sample_idx)
for sid in sample_ids:
    data_i = df[df["Sample_idx"] == sid]
    t_obs = data_i["Time"].values
    y_obs = data_i["Diameter"].values

    # 多次后验预测
    preds = []
    for j in range(n_draws):
        eta = eta_samples[sid, j]
        m = m_samples[sid, j]
        gamma = gamma_samples[j]
        pred = (eta / gamma)**(1 / (1 - m)) * (1 - np.exp(-gamma * (1 - m) * t_obs))**(1 / (1 - m))
        preds.append(pred)

    preds = np.array(preds)  # shape: (n_draws, len(t_obs))
    pred_median = np.median(preds, axis=0)

    residuals = y_obs - pred_median

    # 将 Sample_id 转换为 EB2 格式
    sample_label = sample_map.get(f"Sample_{sid}", f"Unknown_{sid}")

    # 存入残差字典
    residual_dict[sample_label] = dict(zip(t_obs, residuals))

# 将字典转换为 DataFrame（行：EB2 标签，列：Time）
residual_df = pd.DataFrame.from_dict(residual_dict, orient="index")

# 对列（时间）排序
residual_df = residual_df.sort_index(axis=1)

# 保存为 CSV
residual_df.to_csv("tree_residuals_timeseries.csv")

print("✅ 残差时序数据（每棵树一行，时间为列）已保存为 CSV 文件：tree_residuals_timeseries.csv")
```

### `G:/wood/2030/sidisong.ipynb` cell `60`

- Output types: `stream`
- Has embedded image output: `False`

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings("ignore")

# 读取残差时间序列（列为时间）
res_df = pd.read_csv("tree_residuals_timeseries.csv", index_col=0)

# 定义期望的排序顺序
sorted_index = [f"EB2-{i}" for i in range(1, 17)]
sample_map_reverse = {v: k for k, v in {
    "Sample_0": "EB2-1", "Sample_1": "EB2-10", "Sample_2": "EB2-12", "Sample_3": "EB2-13",
    "Sample_4": "EB2-14", "Sample_5": "EB2-15", "Sample_6": "EB2-16", "Sample_7": "EB2-17",
    "Sample_8": "EB2-2", "Sample_9": "EB2-3", "Sample_10": "EB2-4", "Sample_11": "EB2-5",
    "Sample_12": "EB2-6", "Sample_13": "EB2-7", "Sample_14": "EB2-8", "Sample_15": "EB2-9"
}.items()}

# 存储每棵树的ARIMA模型结果
results = []

# 创建图像文件夹保存每棵树的 ACF/PACF 图（如需）
import os
os.makedirs("acf_pacf_plots", exist_ok=True)

for tree_id, row in res_df.iterrows():
    series = row.dropna().values  # 清理缺失
    times = row.dropna().index.astype(str)

    # if len(series) < 10:
    #     continue  # 数据点太少，跳过

    # --- Step 1: ADF检验 ---
    adf_result = adfuller(series)
    p_adf = adf_result[1]
    d = 0 if p_adf < 0.05 else 1  # 显著平稳则 d=0，否则一阶差分

    # --- Step 2: 差分 ---
    series_diff = np.diff(series) if d == 1 else series

    # --- Step 3: 绘制 ACF & PACF ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    plot_acf(series_diff, ax=axes[0], title=f"{tree_id} ACF")
    plot_pacf(series_diff, ax=axes[1], title=f"{tree_id} PACF", method='ywm')
    plt.tight_layout()
    plt.savefig(f"acf_pacf_plots/{tree_id}_acf_pacf.png")
    plt.close()

    # --- Step 4: ARIMA模型拟合 ---
    best_aic = np.inf  # 初始化为无穷大，越小越好
    best_order = None
    best_model = None

    for p in range(3):
        for q in range(3):
            try:
                model = ARIMA(series, order=(p, d, q))
                fitted = model.fit()
                if fitted.aic < best_aic:  # AIC 越小越好
                    best_aic = fitted.aic
                    best_order = (p, d, q)
                    best_model = fitted
            except:
                continue

    if best_model is None:
        continue

    # --- Step 5: Ljung-Box检验 ---
    lb_pvalue = acorr_ljungbox(best_model.resid, lags=[min(10, len(best_model.resid)//2)], return_df=True)['lb_pvalue'].iloc[0]
    white_noise = lb_pvalue > 0.05  # 残差是否为白噪声
    sample_map = {
        "Sample_0": "EB2-1", "Sample_1": "EB2-10", "Sample_2": "EB2-12", "Sample_3": "EB2-13",
        "Sample_4": "EB2-14", "Sample_5": "EB2-15", "Sample_6": "EB2-16", "Sample_7": "EB2-17",
        "Sample_8": "EB2-2", "Sample_9": "EB2-3", "Sample_10": "EB2-4", "Sample_11": "EB2-5",
        "Sample_12": "EB2-6", "Sample_13": "EB2-7", "Sample_14": "EB2-8", "Sample_15": "EB2-9"
    }

    # 更新 tree_id 为 EB2 格式
    eb2_id = sample_map.get(tree_
```

### `G:/wood/2030/sidisong.ipynb` cell `62`

- Output types: `stream`
- Has embedded image output: `False`

```python
import pandas as pd
import numpy as np

# 读取年轮宽度的原始数据（时间序列形式，行为 Sample，列为时间）
ring_df = pd.read_csv("tree_residuals_timeseries.csv", index_col=0)

# 结果列表
records = []

for sample_id, row in ring_df.iterrows():
    values = row.dropna().values  # 当前树的时间序列
    if len(values) < 4:
        continue  # 至少要能看3阶滞后
    record = {"Sample": sample_id}
    for k in range(1, 4):  # lag-1, 2, 3
        y_now = values[k:]
        y_lag = values[:-k]
        if len(y_now) == len(y_lag):
            corr = np.corrcoef(y_now, y_lag)[0, 1]
            record[f"Lag{k}_corr"] = corr
        else:
            record[f"Lag{k}_corr"] = np.nan
    records.append(record)

# 转为表格
lag_corr_df = pd.DataFrame(records)
lag_corr_df.to_csv("tree_ring_lag_correlation.csv", index=False)

print("✅ 每棵树的滞后相关系数（Lag-1 ~ Lag-3）已保存为 tree_ring_lag_correlation.csv")
```

### `G:/wood/2030/sidisong.ipynb` cell `63`

- Output types: `display_data`
- Has embedded image output: `True`

```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf, pacf
from scipy.stats import norm

# 读取数据
res_df = pd.read_csv("tree_residuals_timeseries.csv", index_col=0)
res_df.index.name = "Sample"  # 将索引名称改为 "Sample" 以匹配后续排序逻辑

# 定义期望的排序顺序
sorted_index = [f"EB2-{i}" for i in range(0, 18)]

# 根据期望顺序重新索引 DataFrame，保留存在的数据
res_df_sorted = res_df.reindex(sorted_index)

max_lag = 5
acf_dict, pacf_dict = {}, {}
acf_pval_dict, pacf_pval_dict = {}, {}

for tree_id, row in res_df_sorted.iterrows():
    series = row.dropna().values
    if len(series) < max_lag + 2:
        continue

    # ADF 判定差分
    d = 0 if adfuller(series)[1] < 0.05 else 1
    series_diff = np.diff(series) if d == 1 else series
    n = len(series_diff)
    nlags_valid = min(max_lag, n // 2 - 1)  # PACF 安全滞后阶数

    # 计算 ACF & PACF（去除 Lag 0）
    acf_vals = acf(series_diff, nlags=nlags_valid, fft=False)[1:]
    pacf_vals = pacf(series_diff, nlags=nlags_valid, method="ywm")[1:]

    # 标准误差和置信区间：假设零相关下误差 ~ 1/√n
    z = np.abs(acf_vals) * np.sqrt(n)
    acf_pvals = 2 * (1 - norm.cdf(z))
    z_p = np.abs(pacf_vals) * np.sqrt(n)
    pacf_pvals = 2 * (1 - norm.cdf(z_p))

    # 补全
    if len(acf_vals) < max_lag:
        acf_vals = np.append(acf_vals, [np.nan] * (max_lag - len(acf_vals)))
        pacf_vals = np.append(pacf_vals, [np.nan] * (max_lag - len(pacf_vals)))
        acf_pvals = np.append(acf_pvals, [1] * (max_lag - len(acf_pvals)))
        pacf_pvals = np.append(pacf_pvals, [1] * (max_lag - len(pacf_pvals)))

    acf_dict[tree_id] = acf_vals
    pacf_dict[tree_id] = pacf_vals
    acf_pval_dict[tree_id] = acf_pvals
    pacf_pval_dict[tree_id] = pacf_pvals

# 构建 DataFrame
acf_df_sorted = pd.DataFrame(acf_dict).T
pacf_df_sorted = pd.DataFrame(pacf_dict).T
acf_pval_df_sorted = pd.DataFrame(acf_pval_dict).T
pacf_pval_df_sorted = pd.DataFrame(pacf_pval_dict).T

acf_df_sorted.columns = [f"Lag {i}" for i in range(1, max_lag + 1)]
pacf_df_sorted.columns = acf_df_sorted.columns
acf_pval_df_sorted.columns = acf_df_sorted.columns
pacf_pval_df_sorted.columns = acf_df_sorted.columns

# 添加显著性星号
def star_sig(df_val, df_pval):
    star_df = df_val.copy().astype(str)
    for r in df_val.index:
        for c in df_val.columns:
            val = df_val.loc[r, c]
            p = df_pval.loc[r, c]
            if pd.isna(val):
                star_df.loc[r, c] = ""
            elif p < 0.001:
                star_df.loc[r, c] = f"{val:.2f}***"
            elif p < 0.01:
                star_df.loc[r, c] = f"{val:.2f}**"
            elif p < 0.05:
                star_df.loc[r, c] = f"{val:.2f}*"
            else:
                star_df.loc[r, c] = f"{val:.2f}"
    return star_df

acf_star_sorted = star_sig(acf_df_sorted, acf_pval_df_sorted)
pacf_star_sorted = star_sig(pacf_df_sorted, pacf_pval_df_sorted)

# ========== 🔽 绘图 ==========
fig, axes = plt.subplots(1, 2, figsize=(18, max(6, 0.4 * len(acf_df_sorted))))

sns.heatmap
```

### `G:/wood/2030/sidisong.ipynb` cell `64`

- Output types: `display_data`
- Has embedded image output: `True`

```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf, pacf
from scipy.stats import norm

# 读取数据
res_df = pd.read_csv("tree_residuals_timeseries.csv", index_col=0)
res_df.index.name = "Sample"  # 将索引名称改为 "Sample" 以匹配后续排序逻辑

# 定义期望的排序顺序
sorted_index = [f"EB2-{i}" for i in range(0, 18)]

# 根据期望顺序重新索引 DataFrame，保留存在的数据
res_df_sorted = res_df.reindex(sorted_index)

max_lag = 5
acf_dict, pacf_dict = {}, {}
acf_pval_dict, pacf_pval_dict = {}, {}

for tree_id, row in res_df_sorted.iterrows():
    series = row.dropna().values
    if len(series) < max_lag + 2:
        continue

    # ADF 判定差分
    d = 0 if adfuller(series)[1] < 0.05 else 1
    series_diff = np.diff(series) if d == 1 else series
    n = len(series_diff)
    nlags_valid = min(max_lag, n // 2 - 1)  # PACF 安全滞后阶数

    # 计算 ACF & PACF（去除 Lag 0）
    acf_vals = acf(series_diff, nlags=nlags_valid, fft=False)[1:]
    pacf_vals = pacf(series_diff, nlags=nlags_valid, method="ywm")[1:]

    # 标准误差和置信区间：假设零相关下误差 ~ 1/√n
    z = np.abs(acf_vals) * np.sqrt(n)
    acf_pvals = 2 * (1 - norm.cdf(z))
    z_p = np.abs(pacf_vals) * np.sqrt(n)
    pacf_pvals = 2 * (1 - norm.cdf(z_p))

    # 补全
    if len(acf_vals) < max_lag:
        acf_vals = np.append(acf_vals, [np.nan] * (max_lag - len(acf_vals)))
        pacf_vals = np.append(pacf_vals, [np.nan] * (max_lag - len(pacf_vals)))
        acf_pvals = np.append(acf_pvals, [1] * (max_lag - len(acf_pvals)))
        pacf_pvals = np.append(pacf_pvals, [1] * (max_lag - len(pacf_pvals)))

    acf_dict[tree_id] = acf_vals
    pacf_dict[tree_id] = pacf_vals
    acf_pval_dict[tree_id] = acf_pvals
    pacf_pval_dict[tree_id] = pacf_pvals

# 构建 DataFrame
acf_df_sorted = pd.DataFrame(acf_dict).T
pacf_df_sorted = pd.DataFrame(pacf_dict).T
acf_pval_df_sorted = pd.DataFrame(acf_pval_dict).T
pacf_pval_df_sorted = pd.DataFrame(pacf_pval_dict).T

acf_df_sorted.columns = [f"Lag {i}" for i in range(1, max_lag + 1)]
pacf_df_sorted.columns = acf_df_sorted.columns
acf_pval_df_sorted.columns = acf_df_sorted.columns
pacf_pval_df_sorted.columns = acf_df_sorted.columns

# 添加显著性星号
def star_sig(df_val, df_pval):
    star_df = df_val.copy().astype(str)
    for r in df_val.index:
        for c in df_val.columns:
            val = df_val.loc[r, c]
            p = df_pval.loc[r, c]
            if pd.isna(val):
                star_df.loc[r, c] = ""
            elif p < 0.001:
                star_df.loc[r, c] = f"{val:.2f}***"
            elif p < 0.01:
                star_df.loc[r, c] = f"{val:.2f}**"
            elif p < 0.05:
                star_df.loc[r, c] = f"{val:.2f}*"
            else:
                star_df.loc[r, c] = f"{val:.2f}"
    return star_df

acf_star_sorted = star_sig(acf_df_sorted, acf_pval_df_sorted)
pacf_star_sorted = star_sig(pacf_df_sorted, pacf_pval_df_sorted)

# ========== 🔽 绘图 ==========
fig, axes = plt.subplots(1, 2, figsize=(18, max(6, 0.4 * len(acf_df_sorted))))

sns.heatmap
```

### `G:/wood/2030/oldcode/2030/sidisong.ipynb` cell `1`

- Output types: `error`
- Has embedded image output: `False`

```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取数据
df = pd.read_csv("/content/grow_result.csv")

# 创建透视表：行为模型，列为样本，值为 R2
pivot_df = df.pivot(index="Model", columns="Sample", values="R2")

# 计算每一行（每个模型）的平均 R²，并添加为新列
pivot_df["Mean $R^2$"] = pivot_df.mean(axis=1)

# 重新排序列：将 “Mean R²” 放在最后一列
cols = [col for col in pivot_df.columns if col != "Mean $R^2$"] + ["Mean $R^2$"]
pivot_df = pivot_df[cols]

# 设置画布大小（根据模型和样本数调整）
plt.figure(figsize=(22, 5))

# 绘制热图
sns.heatmap(
    pivot_df,
    cmap="YlGnBu",
    linewidths=0.5,
    linecolor='gray',
    annot=True,
    fmt=".3f",
    cbar_kws={"label": "$R^2$ Value"},
    vmin=0.9,
    vmax=1.0
)

# 美化图
plt.title("Heatmap of $R^2$ values by Model and Tree (with Mean $R^2$)", fontsize=16)
plt.xlabel("Sample")
plt.ylabel("Model")
plt.xticks(rotation=90)
plt.yticks(fontsize=12)

# 保存图像
plt.tight_layout()
plt.savefig("R2_heatmap_with_mean.png", dpi=300)
plt.show()
```

### `G:/wood/2030/oldcode/2030/sidisong.ipynb` cell `48`

- Output types: ``
- Has embedded image output: `False`

```python
import pandas as pd
import numpy as np

# 获取后验参数样本
posterior = trace.posterior
n_draws = 300  # 采样次数控制精度
eta_samples = posterior["eta"].stack(sample=("chain", "draw")).values[:, :n_draws]
m_samples = posterior["m"].stack(sample=("chain", "draw")).values[:, :n_draws]
gamma_samples = posterior["gamma"].stack(sample=("chain", "draw")).values[:n_draws]

# 残差存储字典：键是 Sample 名，值是 {time: residual}
residual_dict = {}

sample_ids = np.unique(sample_idx)
for sid in sample_ids:
    data_i = df[df["Sample_idx"] == sid]
    t_obs = data_i["Time"].values
    y_obs = data_i["Diameter"].values

    # 多次后验预测
    preds = []
    for j in range(n_draws):
        eta = eta_samples[sid, j]
        m = m_samples[sid, j]
        gamma = gamma_samples[j]
        pred = (eta / gamma)**(1 / (1 - m)) * (1 - np.exp(-gamma * (1 - m) * t_obs))**(1 / (1 - m))
        preds.append(pred)
    preds = np.array(preds)  # shape: (n_draws, len(t_obs))
    pred_median = np.median(preds, axis=0)

    residuals = y_obs - pred_median

    # 存入残差字典
    sample_label = f"Sample_{sid}"
    residual_dict[sample_label] = dict(zip(t_obs, residuals))

# 将字典转换为 DataFrame（行：Sample，列：Time）
residual_df = pd.DataFrame.from_dict(residual_dict, orient="index")

# 对列（时间）排序
residual_df = residual_df.sort_index(axis=1)

# 保存为 CSV
residual_df.to_csv("tree_residuals_timeseries.csv")

print("✅ 残差时序数据（每棵树一行，时间为列）已保存为 CSV 文件：tree_residuals_timeseries.csv")
```

### `G:/wood/2030/oldcode/2030/sidisong.ipynb` cell `49`

- Output types: ``
- Has embedded image output: `False`

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
import warnings
warnings.filterwarnings("ignore")

# 读取残差时间序列（列为时间）
res_df = pd.read_csv("tree_residuals_timeseries.csv", index_col=0)

# 存储每棵树的ARIMA模型结果
results = []

# 创建图像文件夹保存每棵树的 ACF/PACF 图（如需）
import os
os.makedirs("acf_pacf_plots", exist_ok=True)

for tree_id, row in res_df.iterrows():
    series = row.dropna().values  # 清理缺失
    times = row.dropna().index.astype(str)

    # if len(series) < 10:
    #     continue  # 数据点太少，跳过

    # --- Step 1: ADF检验 ---
    adf_result = adfuller(series)
    p_adf = adf_result[1]
    d = 0 if p_adf < 0.05 else 1  # 显著平稳则 d=0，否则一阶差分

    # --- Step 2: 差分 ---
    series_diff = np.diff(series) if d == 1 else series

    # --- Step 3: 绘制 ACF & PACF ---
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    plot_acf(series_diff, ax=axes[0], title=f"{tree_id} ACF")
    plot_pacf(series_diff, ax=axes[1], title=f"{tree_id} PACF", method='ywm')
    plt.tight_layout()
    plt.savefig(f"acf_pacf_plots/{tree_id}_acf_pacf.png")
    plt.close()

    # --- Step 4: ARIMA模型拟合 ---
    best_llf = -np.inf
    best_order = None
    best_model = None
    for p in range(3):
        for q in range(3):
            try:
                model = ARIMA(series, order=(p, d, q))
                fitted = model.fit()
                if fitted.llf > best_llf:  # log-likelihood 越大越好
                    best_llf = fitted.llf
                    best_order = (p, d, q)
                    best_model = fitted
            except:
                continue


    if best_model is None:
        continue

    # --- Step 5: Ljung-Box检验 ---
    lb_pvalue = acorr_ljungbox(best_model.resid, lags=[min(10, len(best_model.resid)//2)], return_df=True)['lb_pvalue'].iloc[0]
    white_noise = lb_pvalue > 0.05  # 残差是否为白噪声

    # --- Step 6: 存储结果 ---
    results.append({
        "Tree": tree_id,
        "ADF p-value": p_adf,
        "Differencing d": d,
        "ARIMA(p,d,q)": best_order,
        "Best AIC": best_aic,
        "Ljung-Box p": lb_pvalue,
        "White noise residuals": white_noise
    })

# 转表格
result_df = pd.DataFrame(results)
result_df.to_csv("arima_model_selection_results.csv", index=False)
print("✅ ARIMA模型选择结果已导出为 arima_model_selection_results.csv")
```

### `G:/wood/2030/oldcode/2030/sidisong.ipynb` cell `51`

- Output types: ``
- Has embedded image output: `False`

```python
import pandas as pd
import numpy as np

# 读取年轮宽度的原始数据（时间序列形式，行为 Sample，列为时间）
ring_df = pd.read_csv("tree_residuals_timeseries.csv", index_col=0)

# 结果列表
records = []

for sample_id, row in ring_df.iterrows():
    values = row.dropna().values  # 当前树的时间序列
    if len(values) < 4:
        continue  # 至少要能看3阶滞后
    record = {"Sample": sample_id}
    for k in range(1, 4):  # lag-1, 2, 3
        y_now = values[k:]
        y_lag = values[:-k]
        if len(y_now) == len(y_lag):
            corr = np.corrcoef(y_now, y_lag)[0, 1]
            record[f"Lag{k}_corr"] = corr
        else:
            record[f"Lag{k}_corr"] = np.nan
    records.append(record)

# 转为表格
lag_corr_df = pd.DataFrame(records)
lag_corr_df.to_csv("tree_ring_lag_correlation.csv", index=False)

print("✅ 每棵树的滞后相关系数（Lag-1 ~ Lag-3）已保存为 tree_ring_lag_correlation.csv")
```

### `G:/wood/2030/oldcode/2030/sidisong.ipynb` cell `52`

- Output types: ``
- Has embedded image output: `False`

```python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller, acf, pacf
from scipy.stats import norm

# 读取数据
res_df = pd.read_csv("tree_residuals_timeseries.csv", index_col=0)

max_lag = 5
acf_dict, pacf_dict = {}, {}
acf_pval_dict, pacf_pval_dict = {}, {}

for tree_id, row in res_df.iterrows():
    series = row.dropna().values
    if len(series) < max_lag + 2:
        continue

    # ADF 判定差分
    d = 0 if adfuller(series)[1] < 0.05 else 1
    series_diff = np.diff(series) if d == 1 else series
    n = len(series_diff)
    nlags_valid = min(max_lag, n // 2 - 1)  # PACF 安全滞后阶数

    # 计算 ACF & PACF（去除 Lag 0）
    acf_vals = acf(series_diff, nlags=nlags_valid, fft=False)[1:]
    pacf_vals = pacf(series_diff, nlags=nlags_valid, method="ywm")[1:]


    # 标准误差和置信区间：假设零相关下误差 ~ 1/√n
    z = np.abs(acf_vals) * np.sqrt(n)
    acf_pvals = 2 * (1 - norm.cdf(z))
    z_p = np.abs(pacf_vals) * np.sqrt(n)
    pacf_pvals = 2 * (1 - norm.cdf(z_p))

    # 补全
    if len(acf_vals) < max_lag:
        acf_vals = np.append(acf_vals, [np.nan] * (max_lag - len(acf_vals)))
        pacf_vals = np.append(pacf_vals, [np.nan] * (max_lag - len(pacf_vals)))
        acf_pvals = np.append(acf_pvals, [1] * (max_lag - len(acf_pvals)))
        pacf_pvals = np.append(pacf_pvals, [1] * (max_lag - len(pacf_pvals)))

    acf_dict[tree_id] = acf_vals
    pacf_dict[tree_id] = pacf_vals
    acf_pval_dict[tree_id] = acf_pvals
    pacf_pval_dict[tree_id] = pacf_pvals

# 构建 DataFrame
acf_df = pd.DataFrame(acf_dict).T
pacf_df = pd.DataFrame(pacf_dict).T
acf_pval_df = pd.DataFrame(acf_pval_dict).T
pacf_pval_df = pd.DataFrame(pacf_pval_dict).T

acf_df.columns = [f"Lag {i}" for i in range(1, max_lag + 1)]
pacf_df.columns = acf_df.columns
acf_pval_df.columns = acf_df.columns
pacf_pval_df.columns = acf_df.columns

# 添加显著性星号
def star_sig(df_val, df_pval):
    star_df = df_val.copy().astype(str)
    for r in df_val.index:
        for c in df_val.columns:
            val = df_val.loc[r, c]
            p = df_pval.loc[r, c]
            if pd.isna(val):
                star_df.loc[r, c] = ""
            elif p < 0.001:
                star_df.loc[r, c] = f"{val:.2f}***"
            elif p < 0.01:
                star_df.loc[r, c] = f"{val:.2f}**"
            elif p < 0.05:
                star_df.loc[r, c] = f"{val:.2f}*"
            else:
                star_df.loc[r, c] = f"{val:.2f}"
    return star_df

acf_star = star_sig(acf_df, acf_pval_df)
pacf_star = star_sig(pacf_df, pacf_pval_df)

# ========== 🔽 绘图 ==========
fig, axes = plt.subplots(1, 2, figsize=(18, max(6, 0.4 * len(acf_df))))

sns.heatmap(acf_df, cmap="coolwarm", center=0, annot=acf_star, fmt="",
            ax=axes[0], linewidths=0.5, linecolor="gray",
            cbar_kws={"label": "ACF Coefficient"})
axes[0].set_title("AR (Residual ACF)", fontsize=14)
axes[0].set_xlabel("Lag")
axes[0].set_ylabel("Tree")

sns.heatmap(pacf_df, cmap="coolwarm", center=0, annot=pa
```

## CSV Previews

### `tree_ring_lag_correlation (1).csv`

Sample | Lag1_corr | Lag2_corr | Lag3_corr
--- | --- | --- | ---
EB2-1 | 0.8660271737994929 | 0.9013966848699898 | 0.946469155566044
EB2-10 | 0.947711024087997 | 0.852339192237933 | 0.8185956084251679
EB2-12 | 0.6641201754208018 | 0.4666013869387934 | 0.1460844067044233
EB2-13 | 0.8655054943487256 | 0.6427617607440049 | 0.3746714670512843
EB2-14 | 0.7462020517338689 | 0.6022891974421772 | 0.5000594946894771
EB2-15 | 0.8679293345164012 | 0.6835468918237695 | 0.4553480598622682
EB2-16 | 0.9326302825726036 | 0.8086484037210805 | 0.59413852844482
EB2-17 | 0.6070072436632119 | 0.1719135723027493 | -0.3682803953059112

### `arima_model_selection_results (4).csv`

Tree | ADF p-value | Differencing d | ARIMA(p,d,q) | Ljung-Box p | White noise residuals
--- | --- | --- | --- | --- | ---
Unknown_EB2-1 | 0.6929968226377623 | 1 | (2, 1, 2) | 0.5592027329712593 | True
Unknown_EB2-10 | 0.0884466483487018 | 1 | (2, 1, 2) | 0.9039963084298932 | True
Unknown_EB2-12 | 0.4519984359594781 | 1 | (2, 1, 2) | 0.9912329196384536 | True
Unknown_EB2-13 | 0.1382766852435613 | 1 | (1, 1, 2) | 0.7784328689322669 | True
Unknown_EB2-14 | 0.2228444336054484 | 1 | (2, 1, 2) | 0.9093927612885684 | True
Unknown_EB2-15 | 0.0 | 0 | (2, 0, 2) | 0.8931234527934768 | True
Unknown_EB2-16 | 0.1921010556831254 | 1 | (2, 1, 1) | 0.4461734060845826 | True
Unknown_EB2-17 | 0.0122888895379235 | 0 | (2, 0, 1) | 0.3221603970492237 | True

### `tree_growth_autocorrelation_summary (2).csv`

Tree | ARIMA(p,d,q) | Differencing d | White noise residuals | Autocorrelation
--- | --- | --- | --- | ---
Unknown_EB2-1 | (2, 1, 2) | 1 | True | Yes
Unknown_EB2-10 | (2, 1, 2) | 1 | True | Yes
Unknown_EB2-12 | (2, 1, 2) | 1 | True | Yes
Unknown_EB2-13 | (1, 1, 2) | 1 | True | Yes
Unknown_EB2-14 | (2, 1, 2) | 1 | True | Yes
Unknown_EB2-15 | (2, 0, 2) | 0 | True | Yes
Unknown_EB2-16 | (2, 1, 1) | 1 | True | Yes
Unknown_EB2-17 | (2, 0, 1) | 0 | True | Yes

## Interpretation

- The notebook heatmap cell reads `tree_residuals_timeseries.csv`, then derives `acf_df` and `pacf_df` on the fly.
- In the same oldcode folder, `tree_ring_lag_correlation (1).csv` stores only `Lag1_corr`, `Lag2_corr`, and `Lag3_corr`; it is not referenced by the notebook heatmap cell.
- Because the notebook does not save `acf_df` / `pacf_df` as CSV before plotting, the exact matrix used for the final heatmap image is not preserved as a standalone file in the repository.
- That means the closest available provenance chain is: `tree_residuals_timeseries.csv` -> notebook ACF/PACF cell -> exported heatmap image `下载.png`.

