"""OpenLY 启动入口。

等效于 ``python -m openly``，使用新 MVVM 架构。
"""

if __name__ == "__main__":
    import sys

    from openly.shell.application import OpenLYApplication

    sys.exit(OpenLYApplication.run())
