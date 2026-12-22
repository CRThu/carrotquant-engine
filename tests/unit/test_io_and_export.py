"""
单元测试：可选 cq.data 加载器 (load_panel) 与统一 3 段配置导出 (Run.export / name)
"""

import importlib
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


def test_load_panel_from_yaml_and_table_override(monkeypatch):
    day_ms = 86_400_000
    base_dates, calls = _install_fake_cqdata(monkeypatch, table_tz="Asia/Shanghai")
    cfg = cqe.EngineConfig(
        data=cqe.DataConfig(
            cqdata_config="D:/QuantProd/config/cqdata.yaml",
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
    assert calls[0] == ("configure", "D:/QuantProd/config/cqdata.yaml")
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
        benchmark="aindex.kline.1d",
        benchmark_symbol="sh.000300",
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
    bt = cqe.backtest.weights(np.full(panel.shape, 0.5), panel, config=cfg.backtest)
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

    # 非空 cqdata_config / source / benchmark_source / tz 校验与非法语义表引用
    _install_fake_cqdata(monkeypatch)
    with pytest.raises(ValueError, match="cqdata_config"):
        cqe.load_panel(cqe.EngineConfig(), table="ashare.kline.1d", cqdata_config="   ")
    with pytest.raises(ValueError, match="source"):
        cqe.load_panel(cqe.EngineConfig(), table="ashare.kline.1d", source="   ")
    with pytest.raises(ValueError, match="tz"):
        cqe.load_panel(cqe.EngineConfig(), table="ashare.kline.1d", tz="   ")
    with pytest.raises(ValueError, match="benchmark_source"):
        cqe.load_panel(
            cqe.EngineConfig(),
            table="ashare.kline.1d",
            benchmark="aindex.kline.1d",
            benchmark_symbol="sh.000300",
            benchmark_source="",
        )
    with pytest.raises(ValueError, match="语义表引用格式无效"):
        cqe.load_panel(cqe.EngineConfig(), table="a.b.c.d")

    # benchmark 缺少 symbol / 只传 benchmark_symbol
    with pytest.raises(ValueError, match="symbol"):
        cqe.load_panel(cqe.EngineConfig(), table="ashare.kline.1d", benchmark="aindex.kline.1d")
    with pytest.raises(ValueError, match="benchmark_symbol"):
        cqe.load_panel(cqe.EngineConfig(), table="ashare.kline.1d", benchmark_symbol="sh.000300")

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
    bt = cqe.backtest.weights(weights, panel, config=eng_cfg.backtest, name="ma_top10/qmt")
    assert bt.name == "ma_top10/qmt"
    bt.analyze(config=eng_cfg.report)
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
    assert files["markdown"] == out_root / "ma_top10/qmt" / "report.md"
    assert files["equity"].suffix == ".parquet"
    assert "ma_top10/qmt - Backtest Report" in files["markdown"].read_text(encoding="utf-8")
    assert "theme-dark" in files["html"].read_text(encoding="utf-8")

    # FactorRun / TriggerRun 未传 name -> 默认落到 factor / trigger 子目录
    score = np.arange(panel.n_steps * panel.n_symbols, dtype=np.float64).reshape(panel.shape)
    fac = cqe.factor.run(score, panel, horizons=(1, 2), quantiles=2)
    assert fac.export(config=eng_cfg)["markdown"].parent == out_root / "factor"

    trig_arr = np.zeros(panel.shape, dtype=np.float64)
    trig_arr[1, 0] = 1.0
    trig = cqe.trigger.run(trig_arr, panel, horizons=(1, 2))
    assert trig.export(config=eng_cfg)["markdown"].parent == out_root / "trigger"

    # 显式 directory / data_format / name 覆盖
    override_dir = tmp_path / "override"
    override_files = bt.export(override_dir, data_format="csv", name="override_name")
    assert override_files["equity"].parent == override_dir
    assert override_files["equity"].suffix == ".csv"

    # 缺失目录、非法 config 类型与导出 name 路径越界 Fail-Fast
    with pytest.raises(ValueError, match="未指定导出目录"):
        bt.export()
    with pytest.raises(TypeError, match="EngineConfig"):
        bt.export(override_dir, config=cqe.ReportConfig())  # type: ignore[arg-type]
    for bad_name in ("../escape", "a/../b", str(tmp_path / "abs_out")):
        with pytest.raises(ValueError, match="相对子路径"):
            bt.export(config=eng_cfg, name=bad_name)
