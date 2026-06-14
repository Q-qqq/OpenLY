"""OpenLY 模块化入口点。

用法::

    python -m openly

等效于旧的 ``python OpenLY.py``。
"""

from openly.shell.application import OpenLYApplication

if __name__ == "__main__":
    import sys

    sys.exit(OpenLYApplication.run())
