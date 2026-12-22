"""
真实本地 CarrotQuant Data (`cq.data`) 标准 SOP 接入模板

前置条件：
1. 已安装 `carrotquant-data` 且本地已同步 A 股日线、复权因子与基准指数数据；
2. 在 `examples/research.yaml` 中设置 `data.cqdata_config` 指向本地 `cqdata.yaml`（留空则不调用 `cq.data.configure()`，沿用 `cq.data` 既有配置：已设 `CQDATA_CONFIG` 时自动加载，否则使用默认配置）。

说明：本脚本为接入模板，不参与常规离线 CI 测试。
"""

from pathlib import Path
import numpy as np

import cq.engine as cqe

STRATEGY_NAME = "ashare_mom20"
DEFAULT_CONFIG = Path(__file__).resolve().parent / "research.yaml"


def _limit_pct(symbol: str) -> float:
    if symbol.startswith("bj."):
        return 0.298
    if symbol.startswith(("sh.688", "sz.300", "sz.301")):
        return 0.198
    return 0.098


def mom_20d(p: cqe.Panel) -> np.ndarray:
    """20 日后复权动量因子（纯向量化，经 check_lookahead 验明无未来函数）"""
    out = np.full(p.shape, np.nan, dtype=np.float64)
    if p.n_steps > 20:
        out[20:] = p.adj_close[20:] / p.adj_close[:-20] - 1.0
    return out


def main() -> None:
    cfg = cqe.load_config(DEFAULT_CONFIG)
    panel = cqe.load_panel(
        cfg,
        table="ashare.kline.1d",
        adj_factor="ashare.adj_factor",
    )
    can_buy, can_sell = cqe.infer_limit_masks(panel, limit_pct=_limit_pct)
    panel = panel.with_tradable(can_buy=can_buy, can_sell=can_sell)

    score = cqe.check_lookahead(mom_20d, panel, sample_steps=5)

    fac = cqe.factor.run(
        score,
        panel,
        config=cfg,
        horizons=(1, 5, 10, 20),
        quantiles=5,
        name=STRATEGY_NAME,
    )
    print(fac.to_markdown(config=cfg))
    # 单路线版本直接 fac.export(config=cfg) 写入 ./report/；本示例同脚本导两路线故显式分目录
    fac.export(Path(cfg.report.dir or "./report") / "factor", config=cfg)

    weights = cqe.backtest.top_k_weights(score, k=20, rebalance_every=5)
    bt = cqe.backtest.weights(weights, panel, config=cfg, name=STRATEGY_NAME)
    print(bt.to_markdown(config=cfg))
    bt.export(Path(cfg.report.dir or "./report") / "backtest", config=cfg)


if __name__ == "__main__":
    main()
