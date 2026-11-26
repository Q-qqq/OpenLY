"""从 ``openly/share/version.py`` 生成 PyInstaller 的 Windows 版本资源。

构建时由 ``OpenLY.spec`` 调用 ``write_version_info()`` 自动生成
``installer/version_info.txt``；也可单独运行检查生成结果::

    python tools/gen_version_info.py

安装包（``installer/OpenLY.iss``）随后直接从 ``OpenLY.exe`` 读取版本，
因此整个项目只有 ``openly/share/version.py`` 一处需要手改版本号。
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION_PY = ROOT / "openly" / "share" / "version.py"
DEFAULT_OUTPUT = ROOT / "installer" / "version_info.txt"

_VERSION_RE = re.compile(r'^__version__\s*=\s*"([^"]+)"', re.MULTILINE)

# PyInstaller 直接 eval 这段文本，VSVersionInfo 等名字由它在内部注入
_TEMPLATE = """\
# -*- mode: python ; coding: utf-8 -*-
# 本文件由 tools/gen_version_info.py 自动生成，请勿手动编辑。
# 仅供 PyInstaller EXE(version=...) 使用。
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={vers},
    prodvers={vers},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo([
      StringTable(
        "080404b0",
        [
          StringStruct("CompanyName", "OpenLY"),
          StringStruct("FileDescription", "OpenLY"),
          StringStruct("FileVersion", "{file_version}"),
          StringStruct("InternalName", "OpenLY"),
          StringStruct("OriginalFilename", "OpenLY.exe"),
          StringStruct("ProductName", "OpenLY"),
          StringStruct("ProductVersion", "{version}")
        ]
      )
    ]),
    VarFileInfo([VarStruct("Translation", [2052, 1200])])
  ]
)
"""


def read_version(version_py: str | Path = VERSION_PY) -> str:
    """读取版本源文件中的 ``__version__``。

    Args:
        version_py: 版本源文件路径，默认 ``openly/share/version.py``。

    Returns:
        版本号字符串，如 ``"3.0.0"``。

    Raises:
        RuntimeError: 文件读取失败或未声明 ``__version__``。
    """
    version_py = Path(version_py)
    try:
        text = version_py.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"读取版本文件失败 path={version_py}") from exc

    match = _VERSION_RE.search(text)
    if match is None:
        raise RuntimeError(f"版本文件中未找到 __version__ path={version_py}")
    return match.group(1)


def numeric_version(version: str) -> tuple[int, int, int, int]:
    """把 SemVer 转成 Windows 版本资源要求的 4 段数字。

    预发布/构建元数据（``-beta.1``、``+g32bc7fa``）会被丢弃，
    只保留主版本号部分。

    Args:
        version: SemVer 版本号，如 ``"3.1.0-beta.1"``。

    Returns:
        四元组，如 ``(3, 1, 0, 0)``。
    """
    core = version.split("+", 1)[0].split("-", 1)[0]
    parts = [int(part) for part in core.split(".")]
    parts = (parts + [0, 0, 0, 0])[:4]
    return parts[0], parts[1], parts[2], parts[3]


def write_version_info(output: str | Path = DEFAULT_OUTPUT) -> Path:
    """生成 PyInstaller 版本资源文件。

    Args:
        output: 输出文件路径，默认 ``installer/version_info.txt``。

    Returns:
        实际写入的文件路径。

    Raises:
        RuntimeError: 写入失败。
    """
    version = read_version()
    nums = numeric_version(version)
    content = _TEMPLATE.format(
        vers=nums,
        file_version=".".join(str(n) for n in nums),
        version=version,
    )

    output = Path(output)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"写入版本资源失败 path={output}") from exc
    return output


def main() -> None:
    """命令行入口。"""
    parser = argparse.ArgumentParser(description="生成 PyInstaller 版本资源文件")
    parser.add_argument(
        "output",
        nargs="?",
        default=str(DEFAULT_OUTPUT),
        help="输出路径，默认 installer/version_info.txt",
    )
    args = parser.parse_args()

    path = write_version_info(args.output)
    print(f"已生成 {path}（version={read_version()}）")


if __name__ == "__main__":
    main()
