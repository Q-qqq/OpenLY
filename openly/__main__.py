"""OpenLY 模块化入口点。

用法::

    python -m openly

等效于旧的 ``python OpenLY.py``。
"""

if __name__ == "__main__":
    import multiprocessing
    import sys

    # 与 OpenLY.py 相同：无控制台时先接上空的 stdout/stderr，再转入 worker。
    from openly import ensure_stdio

    ensure_stdio()

    # 与 OpenLY.py 相同：冻结后的子进程必须在启动界面前转入 worker，否则会再开窗口。
    multiprocessing.freeze_support()

    from openly.shell.application import OpenLYApplication

    sys.exit(OpenLYApplication.run())
