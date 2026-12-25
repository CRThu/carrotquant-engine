"""
单元测试：统一强类型 3 段配置中心 (tests/unit/test_config.py)
"""

from pathlib import Path
import numpy as np
import pytest

import cq.engine as cqe


def test_backtest_config_json_yaml_and_meta_keys(tmp_path: Path):
    cfg = cqe.BacktestConfig(
        initial_cash=500_000.0,
        matching_mode="close",
        commission_rate=0.0005,
        tz="Asia/Shanghai",
        enable_t1=False,
        start_date="2024-01-01",
        end_date="2024-12-31",
    )
    assert cqe.BacktestConfig().tz is None
    assert cqe.BacktestConfig().start_date is None
    assert cqe.BacktestConfig().end_date is None

    # from_dict 安全忽略 BacktestResult.config 附带的 route/normalize 元字段
    d_with_meta = cfg.to_dict(route="weights", normalize=True)
    assert cqe.BacktestConfig.from_dict(d_with_meta) == cfg

    # JSON / YAML 字符串与文件往返
    assert cqe.BacktestConfig.from_json(cfg.to_json()) == cfg
    j_path = tmp_path / "bt.json"
    cfg.to_json(j_path)
    assert cqe.BacktestConfig.from_file(j_path) == cfg

    assert cqe.BacktestConfig.from_yaml(cfg.to_yaml()) == cfg
    y_path = tmp_path / "bt.yaml"
    cfg.to_yaml(y_path)
    assert cqe.BacktestConfig.from_file(y_path) == cfg

    # 未知字段（包括已删除的旧字段）Fail-Fast
    for removed_key in ("stamp_duty_rate", "min_commission", "lot_size"):
        with pytest.raises(ValueError, match="未知配置键"):
            cqe.BacktestConfig.from_dict({removed_key: 1})
    with pytest.raises(ValueError, match="start_date"):
        cqe.BacktestConfig(start_date="   ")
    with pytest.raises(ValueError, match="end_date"):
        cqe.BacktestConfig(end_date="   ")
    with pytest.raises(ValueError, match="不支持的配置文件扩展名"):
        cqe.BacktestConfig.from_file(tmp_path / "bt.toml")


def test_benchmark_data_report_config_defaults_and_validation(tmp_path: Path):
    bc = cqe.BenchmarkConfig(
        table="aindex.kline.1d",
        symbol="sh.000300",
        source="baostock",
    )
    assert cqe.BenchmarkConfig.from_yaml(bc.to_yaml()) == bc
    with pytest.raises(ValueError, match="table"):
        cqe.BenchmarkConfig(table="   ", symbol="sh.000300")
    with pytest.raises(ValueError, match="symbol"):
        cqe.BenchmarkConfig(table="aindex.kline.1d", symbol="   ")
    with pytest.raises(ValueError, match="未知配置键"):
        cqe.BenchmarkConfig.from_dict({"table": "a", "symbol": "b", "market": "aindex"})

    dc = cqe.DataConfig()
    assert dc.cqdata_config is None
    assert dc.source is None
    assert dc.benchmark is None
    dc_custom = cqe.DataConfig(
        cqdata_config="D:/QuantProd/config/cqdata.yaml",
        source={
            "ashare.kline.1d": "qmt",
            "ashare.adj_factor": "qmt",
            "ashare.dragon_tiger": "eastmoney",
            "aindex.kline.1d": "baostock",
        },
        benchmark=bc,
    )
    assert cqe.DataConfig.from_yaml(dc_custom.to_yaml()) == dc_custom
    assert dc_custom.source["ashare.dragon_tiger"] == "eastmoney"  # type: ignore[index]
    with pytest.raises(TypeError):
        dc_custom.source["new"] = "yahoo"  # type: ignore[index]
    with pytest.raises(TypeError, match="data.source"):
        cqe.DataConfig(source=123)  # type: ignore[arg-type]
    for legacy_key in ("tables", "market", "table", "adj_factor", "adj_factor_col"):
        with pytest.raises(ValueError, match="未知配置键"):
            cqe.DataConfig.from_dict({legacy_key: "x"})
    with pytest.raises(TypeError, match="BenchmarkConfig"):
        cqe.DataConfig(benchmark={"table": "a", "symbol": "b"})  # type: ignore[arg-type]

    # ReportConfig 合并导出、主题、无风险利率与展示密度
    rc = cqe.ReportConfig()
    assert rc.dir is None
    assert rc.data_format == "parquet"
    assert rc.theme == "light"
    assert rc.risk_free_rate == 0.0
    assert rc.rolling_window == 60
    assert rc.top_n_symbols == 10
    assert rc.max_chart_points == 500

    rc_custom = cqe.ReportConfig(
        dir="./outputs",
        data_format="csv",
        theme="dark",
        risk_free_rate=0.02,
        rolling_window=np.int64(30),
        top_n_symbols=np.int32(5),
        max_chart_points=np.int64(200),
    )
    rc_path = tmp_path / "report.yml"
    rc_custom.to_yaml(rc_path)
    assert cqe.ReportConfig.from_file(rc_path) == rc_custom
    assert cqe.ReportConfig.from_json(rc_custom.to_json()) == rc_custom

    with pytest.raises(ValueError, match="data_format"):
        cqe.ReportConfig(data_format="xlsx")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="theme"):
        cqe.ReportConfig(theme="sepia")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="risk_free_rate"):
        cqe.ReportConfig(risk_free_rate="0.02")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rolling_window"):
        cqe.ReportConfig(rolling_window=1)
    with pytest.raises(ValueError, match="未知配置键"):
        cqe.ReportConfig.from_dict({"split_date": "2024-06-01"})
    with pytest.raises(ValueError, match="未知配置键"):
        cqe.ReportConfig.from_dict({"bt_trades": False})


def test_engine_config_three_sections_and_load_config(tmp_path: Path, monkeypatch):
    eng = cqe.EngineConfig(
        data=cqe.DataConfig(
            cqdata_config="D:/QuantProd/config/cqdata.yaml",
            source="qmt",
            benchmark=cqe.BenchmarkConfig(
                table="aindex.kline.1d",
                symbol="sh.000300",
                source="baostock",
            ),
        ),
        backtest=cqe.BacktestConfig(
            initial_cash=250_000.0,
            freq="1d",
            start_date="2024-01-01",
            end_date="2024-12-31",
        ),
        report=cqe.ReportConfig(
            dir="./outputs",
            data_format="parquet",
            theme="dark",
            risk_free_rate=0.015,
        ),
    )

    # YAML / JSON 往返与 load_config 环境变量
    y_path = tmp_path / "research.yaml"
    j_path = tmp_path / "research.json"
    eng.to_yaml(y_path)
    eng.to_json(j_path)
    assert cqe.load_config(y_path) == eng
    assert cqe.EngineConfig.from_file(j_path) == eng

    monkeypatch.setenv(cqe.ENGINE_CONFIG_ENV, str(y_path))
    assert cqe.load_config() == eng
    monkeypatch.delenv(cqe.ENGINE_CONFIG_ENV, raising=False)
    with pytest.raises(ValueError, match=cqe.ENGINE_CONFIG_ENV):
        cqe.load_config()

    # 部分 YAML（含未加引号日期）与空 YAML 默认填充
    partial = cqe.EngineConfig.from_yaml(
        "backtest:\n  initial_cash: 300000\n  start_date: 2024-01-01\n  end_date: 2024-06-30\n"
    )
    assert partial.data == cqe.DataConfig()
    assert partial.backtest.initial_cash == 300_000.0
    assert partial.backtest.start_date == "2024-01-01"
    assert partial.backtest.end_date == "2024-06-30"
    assert partial.report == cqe.ReportConfig()
    assert cqe.EngineConfig.from_yaml("") == cqe.EngineConfig()

    # 已移除的旧顶层键 Fail-Fast
    for legacy_key in ("cqdata_config", "market", "source", "sources", "metrics", "export"):
        with pytest.raises(ValueError, match="未知顶层配置键"):
            cqe.EngineConfig.from_dict({legacy_key: {}})


def test_config_validation_error_branches(tmp_path: Path):
    from cq.engine.config import _normalize_value

    assert _normalize_value(np.bool_(True)) is True
    assert _normalize_value(np.float32(1.5)) == pytest.approx(1.5)

    with pytest.raises(ValueError, match="有限数值"):
        cqe.BacktestConfig(initial_cash=float("nan"))
    with pytest.raises(ValueError, match="initial_cash"):
        cqe.BacktestConfig(initial_cash="100000")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="commission_rate"):
        cqe.BacktestConfig(commission_rate=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="commission_rate"):
        cqe.BacktestConfig(commission_rate=1.0)
    with pytest.raises(ValueError, match="commission_rate"):
        cqe.BacktestConfig(commission_rate=1.5)
    with pytest.raises(TypeError, match="JSON 字符串"):
        cqe.BacktestConfig.from_json(tmp_path / "bt.json")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="YAML 字符串"):
        cqe.BacktestConfig.from_yaml(tmp_path / "bt.yaml")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="data"):
        cqe.EngineConfig(data={})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="backtest"):
        cqe.EngineConfig(backtest={})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="report"):
        cqe.EngineConfig(report={})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Mapping"):
        cqe.EngineConfig.from_dict("bad")  # type: ignore[arg-type]

    bt_c = cqe.BacktestConfig(initial_cash=200_000.0)
    assert cqe.EngineConfig.from_dict({"backtest": bt_c}).backtest is bt_c


def test_engine_config_base_dir_and_path_resolution(tmp_path: Path):
    from cq.engine.config import resolve_config_path

    cfg_dir = tmp_path / "research_root" / "sub"
    cfg_dir.mkdir(parents=True)
    y_path = cfg_dir / "research.yaml"
    raw_cfg = cqe.EngineConfig(
        data=cqe.DataConfig(cqdata_config="../shared/cqdata.yaml"),
        report=cqe.ReportConfig(dir="./report"),
    )
    raw_cfg.to_yaml(y_path)

    loaded = cqe.load_config(y_path)
    # _base_dir 为内部字段：不参与等价比较、repr 与序列化
    assert loaded == raw_cfg
    assert loaded._base_dir == cfg_dir.resolve()
    assert "_base_dir" not in loaded.to_dict()
    assert "_base_dir" not in loaded.to_yaml()
    assert "_base_dir" not in repr(loaded)
    assert raw_cfg._base_dir is None

    # resolve_config_path: 相对路径按锚点解析，绝对路径原样返回
    assert resolve_config_path("./report", loaded._base_dir) == (cfg_dir / "report").resolve()
    assert resolve_config_path("../shared/cqdata.yaml", loaded._base_dir) == (
        tmp_path / "research_root" / "shared" / "cqdata.yaml"
    ).resolve()
    abs_p = (tmp_path / "abs_dir").resolve()
    assert resolve_config_path(abs_p, loaded._base_dir) == abs_p
    assert resolve_config_path("./rel", None) == (Path.cwd() / "rel").resolve()
