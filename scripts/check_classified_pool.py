"""分类股池联调。默认虚构数据；--research才连接学校，不调用LLM、不下单。"""

import argparse
from datetime import date, datetime, time
import json
from pathlib import Path
import sys
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from submission.agent import feedback_text, to_plan
from submission.stock_pool import BEIJING, POOL, STYLE, PoolDataError, build_classified_pool
from scripts.pool_fixtures import FixtureData


def write_failure(output, prefix, as_of, cutoff, code, stage, diagnostics=None):
    """失败也覆盖最新报告，避免把上次成功结果误认成这次取数结果。"""
    from research_common import MESSAGES
    hint = MESSAGES.get(code, "请按错误编号检查对应资源与数据要求。")
    result = {"schema_version": "classified-pool-v3", "completed": False,
        "input_source": "school_research_data" if prefix == "research" else "FICTIONAL_TEST_ONLY",
        "trading_date": as_of.isoformat(), "data_cutoff": cutoff.isoformat(),
        "plan_status": "RESEARCH_FAILED", "error_code": code, "failure_stage": stage,
        "diagnostics": diagnostics or {}, "data_coverage_verified": False,
        "report_visibility_verified": False, "classifications": {},
        "automatic_orders_sent": False}
    (output / f"{prefix}-result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    (output / f"{prefix}-report.md").write_text(
        f"# 分类股池联调未完成\n\n交易日：{as_of}。截止：{cutoff.isoformat()}。\n\n"
        f"错误：`{code}`。阶段：`{stage}`。{hint}\n\n"
        "指数和个股行情覆盖均未验证；没有有效分类结果，也没有发送订单。\n"
        "网络预检失败不能用于判断账号、数据缺失或股票风险。\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", action="store_true", help="用本机.env读取学校数据；不会保存完整行情或财报")
    parser.add_argument("--full-fixture", action="store_true", help="用500只虚构股票和默认参数验证完整规模")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date(2026, 11, 20), help="目标交易日，默认2026-11-20")
    args = parser.parse_args()
    if args.research and args.full_fixture:
        parser.error("--research和--full-fixture不能同时使用。")
    cutoff = datetime.combine(args.as_of, time(), BEIJING)
    output = ROOT / "output/classified-pool"
    output.mkdir(parents=True, exist_ok=True)
    prefix = "research" if args.research else "full-fixture" if args.full_fixture else "fixture"
    stage = "fixture_build"
    try:
        if args.research:
            from research_common import connect, preflight, settings
            stage = "local_configuration"
            values = settings()
            stage = "network_preflight"
            preflight(values)
            stage = "remote_connect"
            with connect(values, timeout_seconds=30) as remote:
                stage = "pool_data_and_classification"
                result = build_classified_pool(remote.data, args.as_of, cutoff)
            source = "school_research_data"
        else:
            if args.as_of != date(2026, 11, 20):
                parser.error("虚构数据例固定为2026-11-20；其他日期请使用--research。")
            result = build_classified_pool(FixtureData(500 if args.full_fixture else 6), args.as_of, cutoff,
                pool=POOL if args.full_fixture else replace(POOL, expected_members=6, target_size=2, reserve_size=2, buffer_rank=4),
                style=STYLE if args.full_fixture else replace(STYLE, min_reference_count=4))
            source = "FICTIONAL_TEST_ONLY"
        plan = to_plan(result)
        result["input_source"] = source
        result["plan_status"] = plan.status
        result["completed"] = True
        stage = "plan_encoding_and_report"
        from arena_sdk.payload import PayloadLimits, encode_payload
        limits = PayloadLimits(profile_id="course-0.2.7", profile_version="1", max_plan_bytes=10_000_000,
            max_state_bytes=10_000_000, max_nesting_depth=16, max_collection_items=256,
            max_mapping_items=256, max_string_bytes=512*1024)
        result["plan_bytes_course_limits"] = encode_payload(plan, limits=limits).payload_size_bytes
        (output / f"{prefix}-result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        (output / f"{prefix}-report.md").write_text(
            f"> 输入：{source}。这是股池与分类联调，不是收益回测。\n\n" + feedback_text(plan), encoding="utf-8")
        ready = sum(r["data_status"] == "READY" for r in result["classifications"].values())
        print(f"来源：{source}；状态：{plan.status}")
        print(f"E={plan.eligible_count}；基础池={len(plan.base_pool)}；替补={len(plan.reserve_pool)}；分类就绪={ready}")
        print(f"报告：output/classified-pool/{prefix}-report.md")
        print("未调用LLM，未发送订单，未计算投资收益。")
        return 0 if plan.status == "RESEARCH_READY" else 1
    except Exception as exc:
        from research_common import error_code
        code = str(exc) if isinstance(exc, PoolDataError) else error_code(exc)
        write_failure(output, prefix, args.as_of, cutoff, code, stage, getattr(exc, "diagnostics", None))
        from research_common import MESSAGES
        print(f"未完成：{code}；阶段：{stage}。{MESSAGES.get(code, '请查看报告中的资源与数据要求。')}")
        print(f"失败报告：output/classified-pool/{prefix}-report.md；指数和个股行情覆盖尚未验证。")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
