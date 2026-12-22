"""
单元测试：可选 cq.data 加载器 (load_panel) 与统一 3 段配置导出 (Run.export / name)
"""

import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pytest

import cq.engine as cqe


class _FakeMatrixData:
    def __init__(self, dates: np.ndarray, symbols: List[str], arrays: Dict[str, np.ndarray]):
        self.dates = dates
        self.symbols = symbols
        self.arrays = arrays


class _FakeAdjFactors:
    def __init__(self, symbols: List[str], factors: np.ndarray):
        self.symbols = symbols
        self._factors = factors

    def for_dates(self, dates: np.ndarray) -> np.ndarray:
        assert len(dates) == self._factors.shape[0]
        return self._factors


def _make_panel(n_steps: int = 12, n_symbols: int = 2, *, tz: str | None = None) -> cqe.Panel:
    day_ms = 86_400_000
    dates = np.arange(n_steps, dtype=np.int64) * day_ms + 1_704_067_200_000
    close = np.linspace(10.0, 12.0, n_steps * n_symbols, dtype=np.float64).reshape(
        n_steps, n_symbols
    )
    return cqe.Panel(
        dates=dates,
        symbols=["sh.600000", "sz.000001"][:n_symbols],
        open=close,
        high=close * 1.01,
        low=close * 0.99,
        close=close,
        volume=np.full((n_steps, n_symbols), 1000.0),
        benchmark=np.linspace(3000.0, 3100.0, n_steps),
        tz=tz,
    )


def _install_fake_cqdata(
    monkeypatch,
    *,
    bench_dates=None,
    bench_close=None,
    calls=None,
    table_tz: str = "Asia/Shanghai",
):
    recorded = calls if calls is not None else []
    day_ms = 86_400_000
    base_dates = np.array([0, day_ms, 2 * day_ms], dtype=np.int64) + 1_704_067_200_000
    symbols = ["sh.600000", "sz.000001"]
    ohlc = np.array([[10.0, 20.0], [10.5, 20.5], [11.0, 21.0]], dtype=np.float64)
    raw_mat = _FakeMatrixData(
        base_dates,
        symbols,
        {
            "open": ohlc,
            "high": ohlc + 0.5,
            "low": ohlc - 0.5,
            "close": ohlc,
            "volume": np.full_like(ohlc, 500.0),
            "amount": ohlc * 500.0,
        },
    )

    if bench_dates is None:
        bench_dates = base_dates
    if bench_close is None:
        bench_close = np.array([[3000.0], [3010.0], [3020.0]], dtype=np.float64)

    class _FakeMR:
        @staticmethod
        def get_timezone(table_id: str, format: str = "auto") -> str:
            recorded.append(("get_timezone", (table_id, format)))
            return table_tz

    class _FakeTS:
        @staticmethod
        def matrix(**kwargs: Any) -> _FakeMatrixData:
            recorded.append(("matrix", kwargs))
            if kwargs["table_id"].startswith("aindex."):
                return _FakeMatrixData(
                    bench_dates,
                    list(kwargs["symbols"]),
                    {"close": bench_close},
                )
            return raw_mat

    class _FakeAdjuster:
        @staticmethod
        def load_factors(**kwargs: Any) -> _FakeAdjFactors:
            recorded.append(("load_factors", kwargs))
            return _FakeAdjFactors(
                list(kwargs["symbols"]),
                np.array([[1.0, 1.0], [1.0, 1.1], [1.0, 1.1]], dtype=np.float64),
            )

    def _resolve_modality_table(expected_category: str, **kwargs: Any):
        recorded.append(("resolve", expected_category, kwargs))
        if kwargs.get("table_id"):
            return _FakeMR(), kwargs["table_id"], "parquet"
        mkt = kwargs["market"]
        dom = kwargs["domain"]
        freq = kwargs.get("freq")
        src = kwargs.get("source") or "qmt"
        if dom == "adj_factor":
            return _FakeMR(), f"{mkt}.adj_factor.{src}", "parquet"
        return _FakeMR(), f"{mkt}.{dom}.{freq}.raw.{src}", "parquet"

    fake_data = types.ModuleType("cq.data")
    fake_data.configure = lambda path: recorded.append(("configure", path))  # type: ignore[attr-defined]
    fake_data.timeseries = _FakeTS()  # type: ignore[attr-defined]
    fake_data.DataAdjuster = _FakeAdjuster()  # type: ignore[attr-defined]

    fake_query = types.ModuleType("cq.data.service.query")
    fake_query.resolve_modality_table = _resolve_modality_table  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "cq.data", fake_data)
    monkeypatch.setitem(sys.modules, "cq.data.service.query", fake_query)
    return base_dates, recorded


def test_load_panel_from_yaml_and_table_override(tmp_path: Path, monkeypatch):
    day_ms = 86_400_000
    abs_cqdata_cfg = str((tmp_path / "cqdata.yaml").resolve())
    base_dates, calls = _install_fake_cqdata(monkeypatch, table_tz="Asia/Shanghai")
    cfg = cqe.EngineConfig(
        data=cqe.DataConfig(
            cqdata_config=abs_cqdata_cfg,
            source="qmt",
            benchmark=cqe.BenchmarkConfig(
                table="aindex.kline.1d",
                symbol="sh.000300",
                source="baostock",
            ),
        ),
        backtest=cqe.BacktestConfig(start_date="2024-01-01", end_date="2024-01-05"),
    )

    # 策略显式传 table/adj_factor，benchmark 与起止日期从 YAML 自动读取（symbols=None 表示全量标的）
    panel = cqe.load_panel(cfg, table="ashare.kline.1d", adj_factor="ashare.adj_factor")
    assert panel.shape == (3, 2)
    assert panel.has_adj is True
    assert panel.tz == "Asia/Shanghai"
    np.testing.assert_allclose(panel.adj_close[:, 1], [20.0, 22.55, 23.1])
    np.testing.assert_allclose(panel.benchmark, [3000.0, 3010.0, 3020.0])

    resolves = [c for c in calls if c[0] == "resolve"]
    assert calls[0] == ("configure", abs_cqdata_cfg)
    assert resolves[0][2]["source"] == "qmt"
    assert ("get_timezone", ("ashare.kline.1d.raw.qmt", "parquet")) in calls
    assert resolves[1][2]["domain"] == "adj_factor"
    assert resolves[1][2]["source"] == "qmt"
    assert resolves[2][2]["market"] == "aindex"
    assert resolves[2][2]["source"] == "baostock"
    lf_calls = [c for c in calls if c[0] == "load_factors"]
    assert lf_calls[0][1]["tz"] == "Asia/Shanghai"
    assert lf_calls[0][1]["field"] == "back_adj_factor"
    mat_calls = [c for c in calls if c[0] == "matrix"]
    assert mat_calls[0][1]["symbols"] is None
    assert mat_calls[0][1]["start_date"] == "2024-01-01"
    assert mat_calls[0][1]["end_date"] == "2024-01-05"

    # 不传 adj_factor 与 load_benchmark=False 返回纯 raw 且无基准
    calls_etf: List[Any] = []
    _install_fake_cqdata(monkeypatch, calls=calls_etf)
    etf_panel = cqe.load_panel(cfg, table="aetf.kline.1d", load_benchmark=False)
    assert etf_panel.has_adj is False
    assert etf_panel.benchmark is None
    assert [c[2]["market"] for c in calls_etf if c[0] == "resolve"] == ["aetf"]

    # 直接传物理 table_id（无 '.'）与 benchmark 时间戳对齐（缺失日保留 NaN）
    calls2: List[Any] = []
    misaligned_dates = np.array(
        [base_dates[0], base_dates[2], base_dates[2] + day_ms], dtype=np.int64
    )
    _install_fake_cqdata(
        monkeypatch,
        bench_dates=misaligned_dates,
        bench_close=np.array([[3000.0], [3020.0], [3030.0]], dtype=np.float64),
        calls=calls2,
    )
    panel2 = cqe.load_panel(
        cfg,
        table="ashare_kline_1d_raw_baostock",
        source="baostock",
    )
    assert panel2.has_adj is False
    assert panel2.benchmark[0] == pytest.approx(3000.0)
    assert np.isnan(panel2.benchmark[1])
    assert panel2.benchmark[2] == pytest.approx(3020.0)
    resolves2 = [c for c in calls2 if c[0] == "resolve"]
    assert resolves2[0][2]["table_id"] == "ashare_kline_1d_raw_baostock"

    # 精确 {表全称: 数据源} 映射（无前缀回退/default；未命中键传 None）
    calls_map: List[Any] = []
    _install_fake_cqdata(monkeypatch, calls=calls_map)
    cfg_map = cqe.EngineConfig(
        data=cqe.DataConfig(
            source={
                "ashare.kline.1d": "qmt",
                "ashare.adj_factor": "baostock",
                "ashare.dragon_tiger": "eastmoney",
                "aindex.kline.1d": "baostock",
            },
            benchmark=cqe.BenchmarkConfig(table="aindex.kline.1d", symbol="sh.000300"),
        )
    )
    cqe.load_panel(cfg_map, table="ashare.kline.1d", adj_factor="ashare.adj_factor")
    map_resolves = [c[2] for c in calls_map if c[0] == "resolve"]
    assert map_resolves[0]["source"] == "qmt"
    assert map_resolves[1]["source"] == "baostock"
    assert map_resolves[2]["source"] == "baostock"
    assert cfg_map.data.source["ashare.dragon_tiger"] == "eastmoney"  # type: ignore[index]

    calls_miss: List[Any] = []
    _install_fake_cqdata(monkeypatch, calls=calls_miss)
    cqe.load_panel(cfg_map, table="aetf.kline.1d", load_benchmark=False)
    assert [c[2]["source"] for c in calls_miss if c[0] == "resolve"] == [None]

    # load_benchmark=False 显式关闭 YAML 基准
    panel_no_b = cqe.load_panel(cfg, table="ashare.kline.1d", load_benchmark=False)
    assert panel_no_b.has_adj is False
    assert panel_no_b.benchmark is None

    # Panel.tz 自动透传至 backtest / metrics / factor / trigger
    bt = cqe.backtest.weights(np.full(panel.shape, 0.5), panel, config=cfg)
    assert bt.result.config["tz"] == "Asia/Shanghai"
    assert bt.metrics.tz == "Asia/Shanghai"
    fac = cqe.factor.run(np.ones(panel.shape), panel, horizons=(1,), quantiles=2)
    assert fac.result.tz == "Asia/Shanghai"
    trig = cqe.trigger.run(np.zeros(panel.shape), panel, horizons=(1,))
    assert trig.result.tz == "Asia/Shanghai"


def test_load_panel_error_handling(monkeypatch):
    with pytest.raises(TypeError, match="EngineConfig"):
        cqe.load_panel({})  # type: ignore[arg-type]

    # 未传 table 参数 Fail-Fast
    with pytest.raises(ValueError, match="必须显式指定 table"):
        cqe.load_panel(cqe.EngineConfig())

    # cq.data 缺失时抛明确 ImportError
    real_import_module = importlib.import_module

    def _block_cqdata(name, *args, **kwargs):
        if name.startswith("cq.data"):
            raise ImportError("no cq.data")
        return real_import_module(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "cq.data", raising=False)
    monkeypatch.delitem(sys.modules, "cq.data.service.query", raising=False)
    monkeypatch.setattr(importlib, "import_module", _block_cqdata)
    with pytest.raises(ImportError, match="carrotquant-data"):
        cqe.load_panel(cqe.EngineConfig(), table="ashare.kline.1d")
    monkeypatch.setattr(importlib, "import_module", real_import_module)

    # 非空 source 校验与非法语义表引用
    _install_fake_cqdata(monkeypatch)
    with pytest.raises(ValueError, match="source"):
        cqe.load_panel(cqe.EngineConfig(), table="ashare.kline.1d", source="   ")
    with pytest.raises(ValueError, match="语义表引用格式无效"):
        cqe.load_panel(cqe.EngineConfig(), table="a.b.c.d")

    # 基准未排序日期 / 多标的 Fail-Fast
    day_ms = 86_400_000
    bad_dates = np.array([day_ms, 0], dtype=np.int64)
    _install_fake_cqdata(monkeypatch, bench_dates=bad_dates, bench_close=np.array([[1.0], [2.0]]))
    cfg_b = cqe.EngineConfig(
        data=cqe.DataConfig(
            source="qmt",
            benchmark=cqe.BenchmarkConfig(table="aindex.kline.1d", symbol="sh.000300"),
        )
    )
    with pytest.raises(ValueError, match="严格升序"):
        cqe.load_panel(cfg_b, table="ashare.kline.1d")

    _install_fake_cqdata(
        monkeypatch,
        bench_close=np.array([[1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]),
    )
    with pytest.raises(ValueError, match="仅包含 1 个标的"):
        cqe.load_panel(cfg_b, table="ashare.kline.1d")


def test_run_name_and_config_driven_export(tmp_path: Path):
    panel = _make_panel(12, 2, tz="Asia/Shanghai")
    out_root = tmp_path / "exports"
    eng_cfg = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(initial_cash=100_000.0),
        report=cqe.ReportConfig(
            dir=str(out_root),
            data_format="parquet",
            theme="dark",
            risk_free_rate=0.01,
        ),
    )

    weights = np.full(panel.shape, 0.5)
    bt = cqe.backtest.weights(weights, panel, config=eng_cfg, name="ma_top10/qmt")
    assert bt.name == "ma_top10/qmt"
    bt.analyze(config=eng_cfg)
    files = bt.export(config=eng_cfg)
    assert set(files.keys()) == {
        "markdown",
        "json",
        "html",
        "equity",
        "trades",
        "round_trips",
        "positions",
    }
    assert files["markdown"] == out_root / "report.md"
    assert files["equity"].suffix == ".parquet"
    assert json.loads(files["json"].read_text(encoding="utf-8"))["metadata"]["name"] == "ma_top10/qmt"
    assert "ma_top10/qmt - Backtest Report" in files["markdown"].read_text(encoding="utf-8")
    assert "theme-dark" in files["html"].read_text(encoding="utf-8")

    # FactorRun / TriggerRun 同样直接落盘到 report.dir（不自动追加子目录）
    fac_dir = tmp_path / "fac_report"
    fac_cfg = cqe.EngineConfig(report=cqe.ReportConfig(dir=str(fac_dir)))
    score = np.arange(panel.n_steps * panel.n_symbols, dtype=np.float64).reshape(panel.shape)
    fac = cqe.factor.run(score, panel, horizons=(1, 2), quantiles=2, name="mom_factor")
    fac_files = fac.export(config=fac_cfg)
    assert fac_files["markdown"].parent == fac_dir
    assert json.loads(fac_files["json"].read_text(encoding="utf-8"))["metadata"]["name"] == "mom_factor"

    trig_dir = tmp_path / "trig_report"
    trig_cfg = cqe.EngineConfig(report=cqe.ReportConfig(dir=str(trig_dir)))
    trig_arr = np.zeros(panel.shape, dtype=np.float64)
    trig_arr[1, 0] = 1.0
    trig = cqe.trigger.run(trig_arr, panel, horizons=(1, 2))
    assert trig.export(config=trig_cfg)["markdown"].parent == trig_dir

    # 显式 directory / name 覆盖（data_format 唯一取自 config）
    override_dir = tmp_path / "override"
    override_files = bt.export(
        override_dir,
        config=cqe.EngineConfig(report=cqe.ReportConfig(data_format="csv")),
        name="override_name",
    )
    assert override_files["equity"].parent == override_dir
    assert override_files["equity"].suffix == ".csv"
    assert json.loads(override_files["json"].read_text(encoding="utf-8"))["metadata"]["name"] == "override_name"

    # 缺失目录与非法 config 类型（含旧子配置直传）Fail-Fast
    with pytest.raises(ValueError, match="未指定导出目录"):
        bt.export()
    with pytest.raises(TypeError, match="EngineConfig"):
        bt.export(override_dir, config=cqe.ReportConfig(data_format="json"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="EngineConfig"):
        cqe.backtest.weights(weights, panel, config=cqe.BacktestConfig())  # type: ignore[arg-type]


def test_unified_engine_config_and_lazy_report_metrics(tmp_path: Path):
    panel = _make_panel(15, 2, tz="Asia/Shanghai")
    out_dir = tmp_path / "unified_report"
    eng_cfg = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(initial_cash=100_000.0, commission_rate=0.001),
        report=cqe.ReportConfig(
            dir=str(out_dir),
            data_format="parquet",
            theme="dark",
            risk_free_rate=0.03,
            rolling_window=5,
        ),
    )

    # 1. weights() 直接传 EngineConfig，不手动调 analyze()，export(config=eng_cfg) 自动按 eng_cfg.report 算指标
    weights = np.full(panel.shape, 0.5)
    bt = cqe.backtest.weights(weights, panel, config=eng_cfg, name="unified_v1")
    assert bt.result.config["commission_rate"] == pytest.approx(0.001)
    assert "theme-dark" in bt.to_html(config=eng_cfg)
    assert bt.metrics.config["risk_free_rate"] == pytest.approx(0.03)

    # 2. strategy() 与 to_markdown/to_html 均支持直接传 EngineConfig（且首次渲染自动按 cfg.report 算指标）
    bt_s = cqe.backtest.strategy(lambda ctx: None, panel, config=eng_cfg, name="unified_strat")
    assert bt_s.result.config["initial_cash"] == pytest.approx(100_000.0)
    md = bt_s.to_markdown(config=eng_cfg)
    assert "unified_strat - Backtest Report" in md
    assert bt_s.metrics.config["risk_free_rate"] == pytest.approx(0.03)
    assert "theme-dark" in bt_s.to_html(config=eng_cfg)

    # 3. 显式 analyze(config=...) 锁定指标，后续 export 不覆盖已显式计算的指标
    bt_exp = cqe.backtest.weights(weights, panel, config=eng_cfg)
    bt_exp.analyze(config=cqe.EngineConfig(report=cqe.ReportConfig(risk_free_rate=0.05)))
    other_cfg = cqe.EngineConfig(
        report=cqe.ReportConfig(dir=str(tmp_path / "other"), risk_free_rate=0.01)
    )
    other_files = bt_exp.export(config=other_cfg)
    assert (
        json.loads(other_files["json"].read_text(encoding="utf-8"))["metadata"]["config"]["risk_free_rate"]
        == pytest.approx(0.05)
    )

    # 4. 顺序免疫：先访问默认 bt.metrics / bt.to_json() 后再传 config=eng_cfg，仍按新 report_cfg 重算并缓存；
    #    to_json(config=eng_cfg) 亦可直接生效，且后续无参 bt.to_json() / bt.metrics 保留该结果
    bt_order = cqe.backtest.weights(weights, panel, config=eng_cfg, name="order_safe")
    assert bt_order.metrics.config["risk_free_rate"] == pytest.approx(0.0)
    js_default = json.loads(bt_order.to_json())
    assert js_default["metadata"]["config"]["risk_free_rate"] == pytest.approx(0.0)
    js_cfg = json.loads(bt_order.to_json(config=eng_cfg))
    assert js_cfg["metadata"]["config"]["risk_free_rate"] == pytest.approx(0.03)
    assert bt_order.metrics.config["risk_free_rate"] == pytest.approx(0.03)
    assert json.loads(bt_order.to_json())["metadata"]["config"]["risk_free_rate"] == pytest.approx(0.03)

    # 不同非显式 config 连续渲染/导出时跟随最新传入配置
    other_rf_cfg = cqe.EngineConfig(
        report=cqe.ReportConfig(dir=str(tmp_path / "order_out"), risk_free_rate=0.04)
    )
    order_files = bt_order.export(config=other_rf_cfg)
    assert (
        json.loads(order_files["json"].read_text(encoding="utf-8"))["metadata"]["config"]["risk_free_rate"]
        == pytest.approx(0.04)
    )
    assert bt_order.metrics.config["risk_free_rate"] == pytest.approx(0.04)

    # 5. FactorRun / TriggerRun 的 run / to_markdown / to_html 兼容 EngineConfig，并自动继承 freq/tz/matching_mode
    score = np.arange(panel.n_steps * panel.n_symbols, dtype=np.float64).reshape(panel.shape)
    sig_1d_cfg = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(freq="1d", matching_mode="close", tz="UTC"),
        report=cqe.ReportConfig(theme="dark"),
    )
    sig_15m_cfg = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(freq="15m", matching_mode="close", tz="UTC"),
        report=cqe.ReportConfig(theme="dark"),
    )
    fac_1d = cqe.factor.run(score, panel, config=sig_1d_cfg, horizons=(1, 2), quantiles=2, name="fac_u")
    fac = cqe.factor.run(score, panel, config=sig_15m_cfg, horizons=(1, 2), quantiles=2, name="fac_u")
    assert fac.result.tz == "UTC"
    assert fac.result.entry == "close"
    s_1d = fac_1d.result.long_short_summary[1]["sharpe"]
    s_15m = fac.result.long_short_summary[1]["sharpe"]
    assert np.isfinite(s_1d) and np.isfinite(s_15m)
    assert s_15m / s_1d == pytest.approx(4.0, rel=1e-12)  # sqrt(252*16 / 252) == 4.0
    assert "fac_u" in fac.to_markdown(config=sig_15m_cfg)
    assert "theme-dark" in fac.to_html(config=sig_15m_cfg)
    trig_arr = np.zeros(panel.shape, dtype=np.float64)
    trig_arr[1, 0] = 1.0
    trig = cqe.trigger.run(trig_arr, panel, config=sig_15m_cfg, horizons=(1, 2), name="trig_u")
    assert trig.result.tz == "UTC"
    assert trig.result.entry == "close"
    assert "trig_u" in trig.to_markdown(config=sig_15m_cfg)
    assert "theme-dark" in trig.to_html(config=sig_15m_cfg)


def test_engine_config_review_regressions(tmp_path: Path, monkeypatch):
    """独立评审回归：仅按 risk_free_rate 判重、analyze(None) 锁定、weights 先校验 config、tz 回退与全入口 TypeError"""
    import cq.engine.api as api_mod

    panel_sh = _make_panel(12, 2, tz="Asia/Shanghai")
    panel_no_tz = _make_panel(12, 2, tz=None)
    weights = np.full(panel_sh.shape, 0.5)
    score = np.arange(panel_sh.n_steps * panel_sh.n_symbols, dtype=np.float64).reshape(
        panel_sh.shape
    )
    trig_arr = np.zeros(panel_sh.shape, dtype=np.float64)
    trig_arr[1, 0] = 1.0

    # 1. _ensure_metrics 仅按 risk_free_rate 判重：None -> EngineConfig() 与切换无关渲染字段不触发重算
    calls = 0
    real_analyze = api_mod.analyze_backtest

    def _counting_analyze(*args: Any, **kwargs: Any):
        nonlocal calls
        calls += 1
        return real_analyze(*args, **kwargs)

    monkeypatch.setattr(api_mod, "analyze_backtest", _counting_analyze)
    bt = cqe.backtest.weights(weights, panel_sh)
    _ = bt.metrics
    assert calls == 1
    bt.to_markdown(config=cqe.EngineConfig())
    bt.to_html(config=cqe.EngineConfig(report=cqe.ReportConfig(theme="dark", rolling_window=5)))
    bt.export(config=cqe.EngineConfig(report=cqe.ReportConfig(dir=str(tmp_path / "r1"), data_format="csv")))
    assert calls == 1
    # 真正变更 risk_free_rate 才重算 1 次
    bt.to_json(config=cqe.EngineConfig(report=cqe.ReportConfig(risk_free_rate=0.02)))
    assert calls == 2

    # 2. 显式 analyze(config=None) 锁定默认口径，后续传不同 risk_free_rate 不覆盖
    bt_lock = cqe.backtest.weights(weights, panel_sh)
    bt_lock.analyze(config=None)
    js = json.loads(
        bt_lock.to_json(config=cqe.EngineConfig(report=cqe.ReportConfig(risk_free_rate=0.05)))
    )
    assert js["metadata"]["config"]["risk_free_rate"] == pytest.approx(0.0)

    # 3. backtest.weights 在跑 check_lookahead 与信号函数前先校验 config（Fail-Fast）
    fn_calls = 0

    def _spy_weights(p: cqe.Panel) -> np.ndarray:
        nonlocal fn_calls
        fn_calls += 1
        return np.full(p.shape, 0.5)

    with pytest.raises(TypeError, match="EngineConfig"):
        cqe.backtest.weights(_spy_weights, panel_sh, config=cqe.BacktestConfig())  # type: ignore[arg-type]
    assert fn_calls == 0

    # 4. tz=None 回退 panel.tz；panel.tz 为 None 时回退 "UTC"
    tz_none_cfg = cqe.EngineConfig(backtest=cqe.BacktestConfig(tz=None))
    fac_sh = cqe.factor.run(score, panel_sh, config=tz_none_cfg, horizons=(1,), quantiles=2)
    trig_sh = cqe.trigger.run(trig_arr, panel_sh, config=tz_none_cfg, horizons=(1,))
    assert fac_sh.result.tz == "Asia/Shanghai"
    assert trig_sh.result.tz == "Asia/Shanghai"
    fac_utc = cqe.factor.run(score, panel_no_tz, config=tz_none_cfg, horizons=(1,), quantiles=2)
    trig_utc = cqe.trigger.run(trig_arr, panel_no_tz, config=tz_none_cfg, horizons=(1,))
    assert fac_utc.result.tz == "UTC"
    assert trig_utc.result.tz == "UTC"

    # 5. 全顶层门面统一拒收子配置对象（无残留双类型兼容）
    bad_bt = cqe.BacktestConfig()
    bad_rp = cqe.ReportConfig()
    for fn in (
        lambda: cqe.factor.run(score, panel_sh, config=bad_bt),  # type: ignore[arg-type]
        lambda: cqe.trigger.run(trig_arr, panel_sh, config=bad_bt),  # type: ignore[arg-type]
        lambda: cqe.backtest.weights(weights, panel_sh, config=bad_bt),  # type: ignore[arg-type]
        lambda: cqe.backtest.strategy(lambda ctx: None, panel_sh, config=bad_bt),  # type: ignore[arg-type]
        lambda: bt.analyze(config=bad_rp),  # type: ignore[arg-type]
        lambda: bt.to_markdown(config=bad_rp),  # type: ignore[arg-type]
        lambda: bt.to_json(config=bad_rp),  # type: ignore[arg-type]
        lambda: bt.to_html(config=bad_rp),  # type: ignore[arg-type]
        lambda: bt.export(tmp_path / "bad", config=bad_rp),  # type: ignore[arg-type]
        lambda: fac_sh.to_markdown(config=bad_rp),  # type: ignore[arg-type]
        lambda: fac_sh.to_html(config=bad_rp),  # type: ignore[arg-type]
        lambda: fac_sh.export(tmp_path / "bad", config=bad_rp),  # type: ignore[arg-type]
        lambda: trig_sh.to_markdown(config=bad_rp),  # type: ignore[arg-type]
        lambda: trig_sh.to_html(config=bad_rp),  # type: ignore[arg-type]
        lambda: trig_sh.export(tmp_path / "bad", config=bad_rp),  # type: ignore[arg-type]
    ):
        with pytest.raises(TypeError, match="EngineConfig"):
            fn()


def test_config_base_dir_cross_cwd_and_report_dir_placeholders(tmp_path: Path, monkeypatch):
    """验证 YAML _base_dir 跨 CWD 路径锚定、显式 directory 保持 CWD 语义与 report.dir 占位符 Fail-Fast"""
    cfg_dir = tmp_path / "strategies" / "mom_v1"
    cfg_dir.mkdir(parents=True)
    other_cwd = tmp_path / "other_cwd"
    other_cwd.mkdir(parents=True)
    cfg_path = cfg_dir / "research.yaml"
    cqe.EngineConfig(
        data=cqe.DataConfig(cqdata_config="../../config/cqdata.yaml"),
        report=cqe.ReportConfig(dir="./reports/{{fixed}}/{type}/{name}"),
    ).to_yaml(cfg_path)

    loaded = cqe.load_config(cfg_path)
    monkeypatch.chdir(other_cwd)

    # 1. load_panel 中相对 cqdata_config 以 YAML 目录为锚点（不受 CWD 影响）
    calls: List[Any] = []
    _install_fake_cqdata(monkeypatch, calls=calls)
    cqe.load_panel(loaded, table="ashare.kline.1d", load_benchmark=False)
    expected_cqdata = str((tmp_path / "config" / "cqdata.yaml").resolve())
    assert calls[0] == ("configure", expected_cqdata)

    # 2. 3 条路线导出时相对 report.dir 均锚定 YAML 目录，并展开 {{}} / {type} / {name}
    panel = _make_panel(12, 2, tz="Asia/Shanghai")
    weights = np.full(panel.shape, 0.5)
    bt = cqe.backtest.weights(weights, panel, config=loaded, name="st_bt")
    bt_files = bt.export(config=loaded)
    assert bt_files["json"].parent == (cfg_dir / "reports" / "{fixed}" / "backtest" / "st_bt").resolve()

    score = np.arange(panel.n_steps * panel.n_symbols, dtype=np.float64).reshape(panel.shape)
    fac = cqe.factor.run(score, panel, config=loaded, horizons=(1, 2), quantiles=2, name="st_fac")
    fac_files = fac.export(config=loaded)
    assert fac_files["json"].parent == (cfg_dir / "reports" / "{fixed}" / "factor" / "st_fac").resolve()

    trig_arr = np.zeros(panel.shape, dtype=np.float64)
    trig_arr[1, 0] = 1.0
    trig = cqe.trigger.run(trig_arr, panel, config=loaded, horizons=(1, 2), name="st_trig")
    trig_files = trig.export(config=loaded)
    assert trig_files["json"].parent == (cfg_dir / "reports" / "{fixed}" / "trigger" / "st_trig").resolve()

    # 3. 显式 directory 保持调用方 CWD 字面语义，不做宏展开且不消费 _base_dir
    literal_dir = Path("literal_{unknown}")
    lit_files = bt.export(literal_dir, config=loaded, name="a/b")
    assert lit_files["json"].parent.resolve() == (other_cwd / literal_dir).resolve()

    # 4. report.dir 无 {name} 占位符时允许自由命名（如含 '/'）
    no_name_cfg = cqe.EngineConfig(report=cqe.ReportConfig(dir="./plain/{type}"))
    plain_files = bt.export(config=no_name_cfg, name="ma_top10/qmt")
    assert plain_files["json"].parent.resolve() == (other_cwd / "plain" / "backtest").resolve()

    # 引用 {name} 时允许片段内合法双点（非路径穿越），如 "v1..v2"
    range_files = bt.export(config=loaded, name="v1..v2")
    assert range_files["json"].parent == (cfg_dir / "reports" / "{fixed}" / "backtest" / "v1..v2").resolve()

    # 5. Fail-Fast: 未知占位符、格式修饰符、孤立花括号、缺失 name、引用 {name} 时路径穿越/非法字符
    with pytest.raises(ValueError, match="未知占位符"):
        bt.export(config=cqe.EngineConfig(report=cqe.ReportConfig(dir="./out/{date}")))
    with pytest.raises(ValueError, match="格式修饰符"):
        bt.export(config=cqe.EngineConfig(report=cqe.ReportConfig(dir="./out/{name:>5}")))
    with pytest.raises(ValueError, match="Single '}'"):
        bt.export(config=cqe.EngineConfig(report=cqe.ReportConfig(dir="./out/bad}")))
    bt_anon = cqe.backtest.weights(weights, panel, config=loaded, name=None)
    with pytest.raises(ValueError, match="未提供有效的 name"):
        bt_anon.export(config=loaded)
    for bad_name in ("../escape", "..", "a/b", "a\\b", "bad:name", "x*y", ".", "trailing."):
        with pytest.raises(ValueError, match="非法路径字符"):
            bt.export(config=loaded, name=bad_name)
