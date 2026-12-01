"""从任何目录启动本项目的离线检查，不读取 .env 或连接真实模型。"""

from pathlib import Path
import json
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    arena = Path(sys.executable).parent / ("arena.exe" if sys.platform == "win32" else "arena")
    if not arena.is_file():
        print("请用项目 .venv 中的 Python 运行，并先安装 requirements-lock.txt。")
        return 2
    for label, path in (
        ("reference", ROOT / "vendor/reference-agent"),
        ("classified-pool", ROOT / "submission"),
    ):
        if not (path / "agent.py").is_file():
            print(f"缺少 {label} 的 agent.py，请查看 README。")
            return 2
        output = ROOT / "output" / label
        output.mkdir(parents=True, exist_ok=True)
        commands = (
            [str(arena), "selfcheck", str(path), "--output", str(output / "selfcheck.json")],
            [str(arena), "daycheck", str(path), "--seed", "42", "--out", str(output / "daycheck")],
        )
        for command in commands:
            print(f"\n{label}: {command[1]}", flush=True)
            result = subprocess.run(command, cwd=ROOT, check=False, capture_output=True, text=True)
            log = output / f"{command[1]}.log"
            log.write_text(result.stdout + result.stderr, encoding="utf-8")
            if result.returncode:
                print(f"检查未通过，请查看 output/{label}/{log.name}。")
                return result.returncode
            report_path = output / "selfcheck.json" if command[1] == "selfcheck" else output / "daycheck/day-report.json"
            report = json.loads(report_path.read_text(encoding="utf-8"))
            status = report.get("overall_status") if command[1] == "selfcheck" else report.get("overall")
            print(f"结果：{status}")
            if status != "PASS":
                print(f"请查看 output/{label}/ 中的报告。")
                return 1
            if command[1] == "daycheck":
                print(f"决策 {len(report['decisions'])} 次，拒单 {len(report['rejections'])} 次。")
    print("\n课程参考 Agent 和当前项目 Agent 的离线检查均已完成。")
    print("这是接口与合成行情联调，不是历史收益回测，也不等于真实新闻模型已验证。")
    print("daycheck 盘中使用合成行情，不代表真实投资业绩。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
