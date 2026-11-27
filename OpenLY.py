"""OpenLY 启动入口。

等效于 ``python -m openly``，使用新 MVVM 架构。
"""

if __name__ == "__main__":
    import multiprocessing
    import sys

    # 必须在 freeze_support 之前：打包后的 DataLoader 子进程会重入本文件。
    # console=False 时 stdout 为 None，进度条收尾会把验证/训练打断。
    # 只导入轻量的 openly 包，避免子进程在接管前拉起 Qt。
    from openly import ensure_stdio

    ensure_stdio()

    # 必须在创建界面之前调用。打包后的 DataLoader / multiprocessing 子进程
    # 会重新执行本文件；没有这行时子进程会再开一个完整的 OpenLY 窗口。
    multiprocessing.freeze_support()

    from openly.shell.application import OpenLYApplication

    sys.exit(OpenLYApplication.run())
