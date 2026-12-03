"""一次性：从 yolo_param_schema 抽取可翻译字符串并生成 catalog。"""
from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = ROOT / "openly/modules/training/contracts/yolo_param_schema.py"
OUT = ROOT / "openly/modules/training/contracts/param_i18n_strings.py"


def main() -> None:
    text = SCHEMA.read_text(encoding="utf-8")
    names = set(re.findall(r'\bname="([^"]+)"', text))
    sections = set(re.findall(r'\bsection="([^"]+)"', text))
    descs = set(re.findall(r'\bdescription="([^"]*)"', text))
    # 三引号 description
    descs |= set(re.findall(r'\bdescription="""(.*?)"""', text, flags=re.S))
    descs |= set(re.findall(r"\bdescription='''(.*?)'''", text, flags=re.S))
    # 去掉空
    descs = {d.replace("\n", " ").strip() for d in descs if d and d.strip()}
    # 仅保留含中文的
    def has_cjk(s: str) -> bool:
        return any("\u4e00" <= c <= "\u9fff" for c in s)

    names = sorted(n for n in names if has_cjk(n))
    sections = sorted(s for s in sections if has_cjk(s))
    descs = sorted(d for d in descs if has_cjk(d))

    lines = [
        '"""参数对话框可翻译字符串目录（供 lupdate 抽取）。',
        "",
        "显示时用 ``tr(\"Param\", source)``；本文件仅登记字面量。",
        '"""',
        "",
        "from __future__ import annotations",
        "",
        "from PySide6.QtCore import QT_TRANSLATE_NOOP",
        "",
        "PARAM_NAMES = (",
    ]
    for n in names:
        lines.append(f'    QT_TRANSLATE_NOOP("Param", {n!r}),')
    lines.append(")")
    lines.append("")
    lines.append("PARAM_SECTIONS = (")
    for s in sections:
        lines.append(f'    QT_TRANSLATE_NOOP("Param", {s!r}),')
    lines.append(")")
    lines.append("")
    lines.append("PARAM_DESCRIPTIONS = (")
    for d in descs:
        lines.append(f'    QT_TRANSLATE_NOOP("Param", {d!r}),')
    lines.append(")")
    lines.append("")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"names={len(names)} sections={len(sections)} descs={len(descs)}")


if __name__ == "__main__":
    main()
