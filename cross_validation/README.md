# `cross_validation/` — 本地真实数据多引擎交叉验证套件

本目录为面向本地真实 A 股行情库（默认 `D:\QuantProd`，可通过环境变量 `CQ_XVAL_DATA_ROOT` 覆盖）的**端到端交叉验证套件**，与 `tests/` 物理隔离，**不纳入 `pytest` 与 CI**，亦不向 `pyproject.toml` 引入第三方重型依赖。

## 覆盖矩阵

| 套件 | 参考实现（独立于 `cq.engine`） | 覆盖条件 | 核心校验项 |
| --- | --- | --- | --- |
| `common.py` (`verify_primitives`) | 纯 `NumPy` 复权价、涨跌停/停牌掩码、Top-K 权重 | 全样本交易日 × 50 只主板 A 股 | 先逐元素校验 `Panel.adj_*`、`infer_limit_masks`、`backtest.top_k_weights`，消除循环论证 |
| `verify_factor.py` | `SciPy` (`pearsonr`/`spearmanr`/`rankdata`) + `Polars`/`NumPy` | `matching_mode=("open", "close")` × `respect_tradable=(True, False)` | `coverage`、`rank_autocorr`、`top_quantile_turnover`、IC/RankIC 全指标、Q1~Q5 与单调性、Long-Short（含夏普/回撤）、Top Excess、逐日 IC 序列与归档 JSON/CSV |
| `verify_trigger.py` | `SciPy` (`ttest_1samp`) + 纯 `NumPy` | 多头金叉 (`+1`) / 空头死叉 (`-1`) / 多空混合 (`-1/0/+1`) × `open/close` × `tradable` | `total_long`/`total_short`、`active_days`、`coverage`、`peak_horizon`、收益/t-stat/胜率/盈亏比/P10/P90、`avg_mae`/`avg_mfe`、月度时间等权指标、逐 Bar `long_count`/`short_count` 守恒与归档 CSV/JSON/Parquet |
| `verify_strategy_ledger.py` | 零 `cq.engine` 纯 Python 逐日撮合账本 + 独立 FIFO 队列 | `matching_mode=("open", "close")` 全套 A 股规则 + 日频量比与同日双 Bar T+1 压力场景 + `backtest.strategy` 事件循环双轨 | `n_trades`、`total_fees`、全样本净值/现金/`cum_fees`/`gross_nav` 曲线（`<1e-12`）、`trades.adj_factor`、独立 FIFO 已实现/未实现盈亏与胜率/获利因子/盈亏比、逐回合 `mae`/`mfe`/`mfe_efficiency`、Sortino/Calmar/MDD、沪深 300 基准归因、T+1 与量比截断显式触发 `>=50` 次、归档 CSV/JSON |
| `verify_strategy_backtrader.py` | `Backtrader` 第三方回测引擎 | `matching_mode=("open"/set_coo, "close"/set_coc)` ×（后复权精确对齐 + 原始价除权扩股等价性） | `0` 拒单、微单上限、有效成交笔数、`final_equity`、`total_fees`、**open 与 close 双模式全样本逐日净值曲线误差与相关性** |

## 一键运行

```powershell
# 直接运行脚本
uv run --no-project --python 3.12 `
  --with-editable 'D:\Quant\carrotquant-data' `
  --with-editable 'D:\Quant\carrotquant-engine' `
  --with backtrader --with scipy --with pandas `
  python 'd:\Quant\carrotquant-engine\cross_validation\run_all.py'

# 或以模块方式运行
uv run --no-project --python 3.12 `
  --with-editable 'D:\Quant\carrotquant-data' `
  --with-editable 'D:\Quant\carrotquant-engine' `
  --with backtrader --with scipy --with pandas `
  python -m cross_validation.run_all
```

运行后汇总结果输出至 `cross_validation/results/summary.md` 与 `summary.json`（强制 `allow_nan=False` 合法 JSON），任一断言失败或套件异常均返回非零退出码。
