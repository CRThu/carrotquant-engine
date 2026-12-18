"""
单元测试：统一强类型配置中心 (tests/unit/test_config.py)
"""

from pathlib import Path
import pytest

import cq.engine as cqe


def test_backtest_config_json_yaml_and_meta_keys(tmp_path: Path):
    cfg = cqe.BacktestConfig(
        initial_cash=500_000.0,
        matching_mode="close",
        commission_rate=0.0002,
        tz="Asia/Shanghai",
        enable_t1=False,
    )
    # from_dict 安全忽略 BacktestResult.config 附带的 route/normalize 元字段
    d_with_meta = cfg.to_dict(route="weights", normalize=True)
    assert cqe.BacktestConfig.from_dict(d_with_meta) == cfg

    # JSON 字符串 & 文件往返
    j_str = cfg.to_json()
    assert cqe.BacktestConfig.from_json(j_str) == cfg
    j_path = tmp_path / "bt.json"
    cfg.to_json(j_path)
    assert cqe.BacktestConfig.from_file(j_path) == cfg

    # YAML 字符串 & 文件往返
    y_str = cfg.to_yaml()
    assert cqe.BacktestConfig.from_yaml(y_str) == cfg
    y_path = tmp_path / "bt.yaml"
    cfg.to_yaml(y_path)
    assert cqe.BacktestConfig.from_file(y_path) == cfg

    # 未知字段 Fail-Fast
    with pytest.raises(ValueError, match="未知配置键"):
        cqe.BacktestConfig.from_dict({"unknown_key": 123})
    with pytest.raises(ValueError, match="不支持的配置文件扩展名"):
        cqe.BacktestConfig.from_file(tmp_path / "bt.toml")


def test_metrics_and_report_config_defaults_compact_and_validation(tmp_path: Path):
    # MetricsConfig 默认全开
    mc = cqe.MetricsConfig()
    assert mc.enable_mfe is True
    assert mc.enable_exit_timing is True
    assert mc.exit_timing_steps == 10
    assert mc.enable_symbol_attribution is True
    assert mc.enable_period_tables is True

    mc_custom = cqe.MetricsConfig(
        risk_free_rate=0.02,
        freq="1w",
        tz="Asia/Shanghai",
        enable_mfe=False,
        exit_timing_steps=5,
    )
    mc_path = tmp_path / "metrics.yml"
    mc_custom.to_yaml(mc_path)
    assert cqe.MetricsConfig.from_file(mc_path) == mc_custom

    with pytest.raises(ValueError, match="exit_timing_steps"):
        cqe.MetricsConfig(exit_timing_steps=0)
    with pytest.raises(TypeError, match="enable_mfe"):
        cqe.MetricsConfig(enable_mfe="yes")  # type: ignore[arg-type]

    # ReportConfig 大类（Tab 级）bool 开关 + compact() 预设 + dark 主题 + 类型校验
    rc = cqe.ReportConfig()
    assert rc.theme == "light"
    assert rc.overview is True and rc.bt_periods is True and rc.trigger_periods is True

    rc_off = cqe.ReportConfig(bt_trades=False, factor_quality=False, trigger_periods=False)
    assert rc_off.bt_trades is False
    assert rc_off.factor_quality is False
    assert rc_off.trigger_periods is False

    rc_compact = cqe.ReportConfig.compact(theme="dark")
    assert rc_compact.theme == "dark"
    assert rc_compact.overview is True and rc_compact.bt_curves is True
    assert rc_compact.bt_trades is False and rc_compact.bt_positions is False and rc_compact.bt_periods is False
    assert rc_compact.factor_ic is True and rc_compact.factor_quantiles is True and rc_compact.factor_quality is False
    assert rc_compact.trigger_event is True and rc_compact.trigger_quality is False and rc_compact.trigger_periods is False

    rc_path = tmp_path / "report.json"
    rc_compact.to_json(rc_path)
    assert cqe.ReportConfig.from_file(rc_path) == rc_compact

    with pytest.raises(ValueError, match="theme"):
        cqe.ReportConfig(theme="sepia")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rolling_window"):
        cqe.ReportConfig(rolling_window=1)
    with pytest.raises(TypeError, match="必须为 bool"):
        cqe.ReportConfig(bt_curves={"rolling_sharpe": False})  # type: ignore[arg-type]


def test_engine_config_aggregate_roundtrip_and_partial_yaml(tmp_path: Path):
    eng = cqe.EngineConfig(
        backtest=cqe.BacktestConfig(initial_cash=250_000.0, tz="Asia/Shanghai"),
        metrics=cqe.MetricsConfig(risk_free_rate=0.015, exit_timing_steps=7),
        report=cqe.ReportConfig.compact(theme="dark"),
    )
    y_path = tmp_path / "engine.yaml"
    j_path = tmp_path / "engine.json"
    eng.to_yaml(y_path)
    eng.to_json(j_path)
    assert cqe.EngineConfig.from_file(y_path) == eng
    assert cqe.EngineConfig.from_file(j_path) == eng

    # 支持仅覆盖部分子段，其余沿用默认值
    partial = cqe.EngineConfig.from_yaml("backtest:\n  initial_cash: 300000\n")
    assert partial.backtest.initial_cash == 300_000.0
    assert partial.metrics == cqe.MetricsConfig()
    assert partial.report == cqe.ReportConfig()

    # 空 YAML 返回全默认 EngineConfig
    assert cqe.EngineConfig.from_yaml("") == cqe.EngineConfig()

    # 未知顶层键 Fail-Fast
    with pytest.raises(ValueError, match="未知顶层配置键"):
        cqe.EngineConfig.from_dict({"extra": {}})


def test_config_numpy_scalars_and_non_numeric_validation():
    import numpy as np

    # P1-3: NumPy 整数标量可正常 JSON/YAML 序列化
    rc = cqe.ReportConfig(
        rolling_window=np.int64(30),
        top_n_symbols=np.int32(5),
        max_chart_points=np.int64(200),
    )
    assert cqe.ReportConfig.from_json(rc.to_json()) == rc
    assert cqe.ReportConfig.from_yaml(rc.to_yaml()) == rc

    # P1-6: 非数值字符串/None 抛明确字段级 ValueError 而非 NumPy ufunc TypeError
    with pytest.raises(ValueError, match="initial_cash"):
        cqe.BacktestConfig(initial_cash="100000")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="commission_rate"):
        cqe.BacktestConfig(commission_rate=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="risk_free_rate"):
        cqe.MetricsConfig(risk_free_rate="0.02")  # type: ignore[arg-type]


def test_config_section_and_engine_error_branches(tmp_path: Path):
    import numpy as np
    from cq.engine.config import _normalize_value

    # _normalize_value 覆盖 np.bool_ / np.floating
    assert _normalize_value(np.bool_(True)) is True
    assert _normalize_value(np.float32(1.5)) == pytest.approx(1.5)

    # ReportConfig 非 bool 大类开关校验
    with pytest.raises(TypeError, match="必须为 bool"):
        cqe.ReportConfig(bt_trades=123)  # type: ignore[arg-type]

    # MetricsConfig 边界校验
    with pytest.raises(ValueError, match="annualization_factor"):
        cqe.MetricsConfig(annualization_factor=-1.0)
    with pytest.raises(ValueError, match="split_date"):
        cqe.MetricsConfig(split_date="   ")
    with pytest.raises(ValueError, match="exit_timing_steps"):
        cqe.MetricsConfig(exit_timing_steps=0)

    # BacktestConfig NaN / from_json / from_yaml 非法输入类型（拒绝 Path 或非 str）
    with pytest.raises(ValueError, match="有限数值"):
        cqe.BacktestConfig(initial_cash=float("nan"))
    with pytest.raises(TypeError, match="JSON 字符串"):
        cqe.BacktestConfig.from_json(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="JSON 字符串"):
        cqe.BacktestConfig.from_json(tmp_path / "bt.json")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="YAML 字符串"):
        cqe.BacktestConfig.from_yaml(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="YAML 字符串"):
        cqe.BacktestConfig.from_yaml(tmp_path / "bt.yaml")  # type: ignore[arg-type]

    # EngineConfig 类型校验与已构造子配置透传
    with pytest.raises(TypeError, match="backtest"):
        cqe.EngineConfig(backtest={})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="metrics"):
        cqe.EngineConfig(metrics={})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="report"):
        cqe.EngineConfig(report={})  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Mapping"):
        cqe.EngineConfig.from_dict("bad")  # type: ignore[arg-type]

    bt_c = cqe.BacktestConfig(initial_cash=200_000.0)
    eng = cqe.EngineConfig.from_dict({"backtest": bt_c})
    assert eng.backtest is bt_c
