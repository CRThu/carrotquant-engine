"""
真实本地 CarrotQuant Data (`cq.data`) 接入模板

前置条件：
1. 已安装 `carrotquant-data` 且本地已同步 A 股日线、复权因子、基准指数等数据；
2. 已配置环境变量 `CQDATA_CONFIG` 指向本地 `cqdata.yaml`。

说明：本脚本为接入模板，不参与常规离线 CI 测试。
"""

from pathlib import Path
import numpy as np

import cq.data
import cq.engine as cqe


def main() -> None:
    start_date = "2023-01-01"
    end_date = "2024-12-31"

    # 1. 读取原始 K 线矩阵与日频权威复权因子（Panel 内正向生成后复权视图）
    m_raw = cq.data.timeseries.matrix(
        ["open", "high", "low", "close", "volume"],
        market="ashare",
        domain="kline",
        freq="1d",
        source="baostock",
        start_date=start_date,
        end_date=end_date,
    )
    factors = cq.data.DataAdjuster.load_factors(
        dates=m_raw.dates,
        symbols=m_raw.symbols,
        factor_table_id="ashare.adj_factor.baostock",
    )

    # 2. 读取基准指数与静态行业表
    m_bench = cq.data.timeseries.matrix(
        ["close"],
        market="aindex",
        domain="kline",
        freq="1d",
        symbols=["sh.000300"],
        start_date=start_date,
        end_date=end_date,
    )
    df_ind = cq.data.fields.read(market="ashare", domain="industry", source="baostock")

    # 3. 零拷贝组装 Panel（直接传入 AdjustmentFactors，无需手动 apply）并推导一字涨跌停掩码
    panel = cqe.Panel.from_matrix(
        raw=m_raw,
        adj_factors=factors,
        benchmark=m_bench,
        fields={"industry": df_ind},
    )
    can_buy, can_sell = cqe.infer_limit_masks(
        panel,
        limit_pct=lambda s: 0.298 if s.startswith("bj.") else (
            0.198 if s.startswith(("sh.688", "sz.300", "sz.301")) else 0.098
        ),
    )
    panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)

    # 4. 20 日动量因子 + 防未来截断自检 + 连续因子评估
    def mom_20d(p: cqe.Panel) -> np.ndarray:
        out = np.full(p.shape, np.nan, dtype=np.float64)
        if p.n_steps > 20:
            out[20:] = p.adj_close[20:] / p.adj_close[:-20] - 1.0
        return out

    score = cqe.check_lookahead(mom_20d, panel, sample_steps=5)
    sig_res = cqe.analyze_signal(score, panel, mode="continuous", horizons=(1, 5, 10, 20), quantiles=5)
    print(sig_res.to_markdown())

    # 5. 目标权重回测 + 归因 + 离线 HTML 报表
    weights = cqe.top_k_weights(score, k=20, rebalance_every=5)
    bt_res = cqe.backtest_weights(weights, panel, initial_cash=1_000_000.0, matching_mode="open")
    metrics = cqe.analyze_backtest(bt_res, tz="Asia/Shanghai")
    print(cqe.backtest_to_markdown(bt_res, metrics, title="A-Share 20D Momentum Top-20"))

    out_dir = Path("reports")
    out_dir.mkdir(exist_ok=True)
    cqe.backtest_to_html(bt_res, metrics, path=out_dir / "ashare_mom20_bt.html", title="A-Share 20D Momentum Top-20")
    cqe.signal_to_html(sig_res, path=out_dir / "ashare_mom20_sig.html", title="A-Share 20D Momentum Factor")


if __name__ == "__main__":
    main()
