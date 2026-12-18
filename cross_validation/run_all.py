"""
本地真实数据全量交叉验证总入口 (cross_validation/run_all.py)

支持直接运行 `python cross_validation/run_all.py` 与模块运行 `python -m cross_validation.run_all`。
依次运行全部 5 个独立交叉验证套件，单套件异常隔离不中断已跑完结果落盘，
任一断言失败或异常即返回退出码 1（零假阳性）。
"""

from __future__ import annotations

import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from common import (
        RESULTS_DIR,
        SampleDataset,
        VerificationSuite,
        load_sample_dataset,
        save_suite_json,
        verify_common_primitives,
    )
    from verify_factor import run_factor_verification
    from verify_strategy_backtrader import run_strategy_backtrader_verification
    from verify_strategy_ledger import run_strategy_ledger_verification
    from verify_trigger import run_trigger_verification
else:
    from .common import (
        RESULTS_DIR,
        SampleDataset,
        VerificationSuite,
        load_sample_dataset,
        save_suite_json,
        verify_common_primitives,
    )
    from .verify_factor import run_factor_verification
    from .verify_strategy_backtrader import run_strategy_backtrader_verification
    from .verify_strategy_ledger import run_strategy_ledger_verification
    from .verify_trigger import run_trigger_verification


def _write_markdown_summary(suites: List[VerificationSuite], elapsed: float, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    all_ok = all(s.all_passed for s in suites)
    total = sum(s.n_total for s in suites)
    passed = sum(s.n_passed for s in suites)
    failed = total - passed
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")

    lines = [
        "# CarrotQuant Engine 本地真实数据交叉验证报告",
        "",
        f"- **生成时间 (UTC)**：{now_utc}",
        f"- **总体结论**：**{'PASS' if all_ok else 'FAIL'}**（{passed}/{total} 项通过，{failed} 项失败，总耗时 {elapsed:.2f}s）",
        "",
        "## 各套件汇总",
        "| 套件 | 状态 | 通过 / 总数 |",
        "| --- | :---: | ---: |",
    ]
    for s in suites:
        lines.append(f"| {s.name} | **{'PASS' if s.all_passed else 'FAIL'}** | {s.n_passed} / {s.n_total} |")

    if failed > 0:
        lines.extend(
            [
                "",
                "## 失败明细",
                "| 套件 | 条件 | 指标 | cq.engine | 参考值 | 差值 | 容差 | 备注 |",
                "| --- | --- | --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for s in suites:
            for r in s.results:
                if not r.passed:
                    lines.append(
                        f"| {r.suite} | {r.case} | {r.metric} | {r.cq_value} | {r.ref_value} | {r.diff} | {r.tolerance} | {r.note} |"
                    )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    t0 = time.perf_counter()
    print("Loading local QuantProd real A-share sample dataset (50 liquid stocks)...")
    ds = load_sample_dataset()
    print(f"Loaded panel shape={ds.panel_tradable.shape} (has_adj={ds.panel_tradable.has_adj})")

    runners: List[Tuple[str, Callable[[SampleDataset], VerificationSuite]]] = [
        ("verify_primitives", verify_common_primitives),
        ("verify_factor", run_factor_verification),
        ("verify_trigger", run_trigger_verification),
        ("verify_strategy_ledger", run_strategy_ledger_verification),
        ("verify_strategy_backtrader", run_strategy_backtrader_verification),
    ]

    suites: List[VerificationSuite] = []
    for name, fn in runners:
        try:
            suites.append(fn(ds))
        except Exception as exc:
            err_suite = VerificationSuite(name=name)
            err_suite.check_equal(
                "suite_execution",
                "unhandled_exception",
                f"{type(exc).__name__}: {exc}",
                "no_exception",
                note=traceback.format_exc().splitlines()[-1],
            )
            suites.append(err_suite)

    for s in suites:
        s.print_summary()

    elapsed = time.perf_counter() - t0
    json_path = RESULTS_DIR / "summary.json"
    md_path = RESULTS_DIR / "summary.md"
    save_suite_json(suites, json_path)
    _write_markdown_summary(suites, elapsed, md_path)

    total = sum(s.n_total for s in suites)
    passed = sum(s.n_passed for s in suites)
    all_ok = all(s.all_passed for s in suites)
    print("\n" + "=" * 72)
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'} ({passed}/{total} checks passed in {elapsed:.2f}s)")
    print(f"Saved: {md_path}")
    print(f"Saved: {json_path}")
    print("=" * 72)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
