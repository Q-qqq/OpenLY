"""界面语言切换 —— QTranslator 安装与取值。

源语言为中文。英文通过 ``resources/i18n/openly_en.qm`` 提供。
不翻译日志、注释、落盘键和用户数据。
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QCoreApplication, QLibraryInfo, QLocale, QTranslator
from PySide6.QtWidgets import QApplication, QWidget

from openly.share.logging_ import LOGGER

# 与 share/__init__.py 中 ROOT 一致，避免循环导入
ROOT = Path(__file__).resolve().parents[2]

# 合法语言码
LANG_ZH_CN = "zh_CN"
LANG_EN = "en"
SUPPORTED_LANGUAGES = frozenset({LANG_ZH_CN, LANG_EN})

_app_translator: QTranslator | None = None
_qt_translator: QTranslator | None = None
_current_language: str = LANG_ZH_CN


def current_language() -> str:
    """当前界面语言码。"""
    return _current_language


def is_english() -> bool:
    """当前是否为英文界面。"""
    return _current_language == LANG_EN


def param_display_name(key: str, name: str) -> str:
    """参数界面显示名：中文用 ``name``，英文用 ``key``。

    Args:
        key: ParamDef.key（如 ``val``）。
        name: ParamDef.name（如 ``验证``）。

    Returns:
        当前语言下的参数标签。
    """
    return key if is_english() else name


def tr(context: str, source: str) -> str:
    """按上下文翻译源中文字符串。

    无 QApplication 或未安装译文时返回源文案。

    Args:
        context: 翻译上下文（如 ``"Param"``、``"Task"``）。
        source: 源中文字符串。

    Returns:
        当前语言下的译文；无译文时为 ``source``。
    """
    if not source:
        return source
    app = QCoreApplication.instance()
    if app is None:
        return source
    return QCoreApplication.translate(context, source)


def install_language(code: str) -> str:
    """安装界面语言。

    ``zh_CN`` 卸掉英文翻译器，界面回到源中文。
    ``en`` 加载应用 ``.qm`` 与 Qt 自带 ``qtbase_en.qm``。

    Args:
        code: ``zh_CN`` 或 ``en``。

    Returns:
        实际生效的语言码。
    """
    global _app_translator, _qt_translator, _current_language

    app = QApplication.instance()
    if app is None:
        LOGGER.warning("安装语言失败：尚无 QApplication")
        return _current_language

    if code not in SUPPORTED_LANGUAGES:
        LOGGER.warning("不支持的语言码 language=%s，回退 zh_CN", code)
        code = LANG_ZH_CN

    # 卸掉旧翻译器
    if _app_translator is not None:
        app.removeTranslator(_app_translator)
        _app_translator = None
    if _qt_translator is not None:
        app.removeTranslator(_qt_translator)
        _qt_translator = None

    if code == LANG_EN:
        app_qm = ROOT / "resources" / "i18n" / "openly_en.qm"
        translator = QTranslator(app)
        if app_qm.is_file() and translator.load(str(app_qm)):
            app.installTranslator(translator)
            _app_translator = translator
        else:
            LOGGER.warning("未找到英文翻译文件 path=%s", app_qm)

        qt_translator = QTranslator(app)
        qt_path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
        if qt_translator.load(QLocale(QLocale.Language.English), "qtbase", "_", qt_path):
            app.installTranslator(qt_translator)
            _qt_translator = qt_translator

    _current_language = code
    LOGGER.info("界面语言已切换为 %s", code)
    return _current_language


def expand_to_fit_content(widget: QWidget) -> None:
    """语言切换后按 sizeHint 加宽窗口，不缩小用户已拉大的尺寸。

    Args:
        widget: 主窗口或对话框。
    """
    widget.updateGeometry()
    hint = widget.sizeHint()
    cur = widget.size()
    new_w = max(cur.width(), hint.width())
    new_h = max(cur.height(), hint.height())
    if new_w > cur.width() or new_h > cur.height():
        widget.resize(new_w, new_h)
