"""同步并校验聚宽可粘贴单文件策略（以根目录 csi500_strategy.py / A12 V11 为准）。"""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "csi500_strategy.py"
DEST = ROOT / "output/joinquant/csi500_strategy.py"


def build() -> str:
    src = SOURCE if SOURCE.is_file() else DEST
    code = src.read_text(encoding="utf-8")
    ast.parse(code)
    return code


if __name__ == "__main__":
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(build(), encoding="utf-8")
    print(DEST)
