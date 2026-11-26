"""项目设置管理模型 —— AppSettings 和 ProjectSettings 的统一管理层。

提供项目的增删改查操作，封装持久化逻辑。
位于 MVVM 的 Model 层，不依赖 Qt，仅操作纯数据合约。
"""

from __future__ import annotations

import glob
import shutil
import time
from pathlib import Path

from openly.share import LOGGER
from openly.share.enums.tasks import canonical_task
from openly.shell.contracts.app_settings import AppSettings
from openly.shell.contracts.project_settings import ProjectEntry, ProjectSettings


class SettingsModel:
    """AppSettings 和 ProjectSettings 的统一管理模型。

    封装项目的增删改查操作和持久化逻辑。
    纯 Python 类，不依赖 Qt，供 ViewModel 层调用。

    用法::

        model = SettingsModel(app_settings)
        proj = model.create_project("/path/to/project", "detect")
        projects = model.list_projects()
        model.delete_project("/path/to/project", from_disk=True)
    """

    def __init__(self, app_settings: AppSettings | None = None) -> None:
        """初始化设置模型，自动从磁盘加载当前设置。

        Args:
            app_settings: 应用级设置实例。为 None 时从 SETTINGS.json 加载。
        """
        if app_settings is not None:
            self.app_settings = app_settings
        else:
            self.app_settings = AppSettings()
            self.load_app_settings()

    # ── 便捷属性 ──────────────────────────────────────

    @property
    def current_project(self) -> str:
        """当前打开的项目路径。"""
        return self.app_settings.current_project

    @property
    def all_project_paths(self) -> list[str]:
        """所有已记录的项目路径（含磁盘上已失效的路径）。"""
        return self.app_settings.all_projects

    @property
    def valid_project_paths(self) -> list[str]:
        """所有有效项目的路径列表（去重且存在）。"""
        return self.app_settings.valid_projects

    def list_project_entries(self) -> list[ProjectEntry]:
        """获取项目列表展示条目（路径、存在性、任务类型）。

        路径存在时只读 ``SETTINGS.json`` 的 ``task`` 字段，不创建或修改
        任何文件 —— ``ProjectSettings.load`` 在文件缺失时会写入默认设置，
        不能用于列表展示。

        Returns:
            按 ``all_projects`` 顺序排列的条目列表（含磁盘上已失效的路径）。
        """
        entries: list[ProjectEntry] = []
        for project_path in self.all_project_paths:
            exists = Path(project_path).exists()
            task = self._read_project_task(project_path) if exists else None
            entries.append(ProjectEntry(path=project_path, exists=exists, task=task))
        return entries

    @staticmethod
    def _read_project_task(project_path: str | Path) -> str | None:
        """读取项目任务类型（只读，不产生副作用）。

        Args:
            project_path: 项目根目录路径。

        Returns:
            规范任务名；文件缺失、解析失败或没有 ``task`` 字段时返回 None。
        """
        from openly.share.file_io import read_json

        settings_file = Path(project_path) / "SETTINGS.json"
        if not settings_file.is_file():
            return None

        try:
            data = read_json(str(settings_file))
        except Exception:
            LOGGER.exception(f"读取项目任务失败 path={settings_file}")
            return None

        task = data.get("task") if isinstance(data, dict) else None
        return canonical_task(str(task)) if task else None

    # ── 项目验证 ──────────────────────────────────────

    @staticmethod
    def is_app_root(project_path: str | Path) -> bool:
        """判断路径是否为应用运行根目录。

        运行根目录下也存在 ``SETTINGS.json``（应用级设置），仅凭文件名
        无法与项目设置区分，必须显式排除，否则运行目录会被误判为项目。

        Args:
            project_path: 待判断的目录路径。

        Returns:
            True 表示该路径就是应用运行根目录。
        """
        from openly.share import ROOT

        try:
            return Path(project_path).resolve() == Path(ROOT).resolve()
        except OSError:
            return False

    @staticmethod
    def check_project(project_path: str | Path) -> bool:
        """检查目录是否为有效的 OpenLY 项目。

        有效项目需同时满足：

        1. 目录存在且不是应用运行根目录；
        2. 目录下存在 ``SETTINGS.json``；
        3. 该文件是**项目**设置（含 ``task`` 字段），而非应用级设置
           （含 ``projects`` / ``style`` 字段）。

        Args:
            project_path: 要检查的目录路径。

        Returns:
            True 表示是有效项目。
        """
        from openly.share.file_io import read_json

        project_path = Path(project_path)
        if not project_path.exists() or not project_path.is_dir():
            return False
        if SettingsModel.is_app_root(project_path):
            return False

        settings_file = project_path / "SETTINGS.json"
        if not settings_file.exists() or not settings_file.is_file():
            return False

        # 用字段内容区分项目设置与应用级设置，避免同名文件误判
        try:
            data = read_json(str(settings_file))
        except Exception:
            LOGGER.exception(f"读取项目设置失败 path={settings_file}")
            return False

        return isinstance(data, dict) and "task" in data

    def validate_project(self, project_path: str | Path) -> bool:
        """检查项目路径是否为有效的 OpenLY 项目。

        实例方法，委托给静态方法 ``check_project``。

        Args:
            project_path: 项目根目录路径。

        Returns:
            True 表示是有效项目。
        """
        return self.check_project(project_path)

    # ── 项目 CRUD ──────────────────────────────────────

    def create_project(
        self,
        project_path: str | Path,
        task: str = "detect",
        model: str = "yolo",
    ) -> ProjectSettings | None:
        """创建新项目。

        在目标路径创建目录和 SETTINGS.json，并注册到应用项目列表。

        Args:
            project_path: 项目根目录路径（应为空文件夹）。
            task: 任务类型（detect / segment / classify / pose / obb）。
            model: 模型类型（yolo 等）。

        Returns:
            创建的 ProjectSettings 实例，目标非空时返回 None。
        """
        project_path = Path(project_path)

        # 应用运行根目录不能作为项目目录（会与应用级 SETTINGS.json 冲突）
        if self.is_app_root(project_path):
            LOGGER.warning(f"创建项目失败，目标是运行根目录 path={project_path}")
            return None

        # 检查目标是否为空
        sub_files = glob.glob(str(project_path / "*"))
        if sub_files:
            return None

        # 创建目录结构
        project_path.mkdir(parents=True, exist_ok=True)

        # 解析枚举（pose 等经 canonical_task 收口，不再静默变成 detect）
        from openly.share.enums.tasks import parse_task_type
        from openly.share.enums.models import ModelType

        task_enum = parse_task_type(task)

        try:
            model_enum = ModelType(model)
        except ValueError:
            model_enum = ModelType.YOLO

        # 构建项目设置并持久化
        project_path_str = str(project_path)
        proj = ProjectSettings(
            name=project_path_str,
            task=task_enum,
            model=model_enum,
            time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        )
        proj.save()

        # 注册到应用设置
        self.app_settings.add_project(project_path_str)
        self.save_app_settings()

        return proj

    def open_project(self, project_path: str | Path) -> ProjectSettings | None:
        """打开已有项目。

        加载项目设置并更新应用设置中的当前项目。

        Args:
            project_path: 项目根目录路径。

        Returns:
            加载的 ProjectSettings 实例，项目无效时返回 None。
        """
        project_path_str = str(Path(project_path))

        if not self.check_project(project_path_str):
            return None

        # 注册到应用设置（更新列表和 current_project）
        self.app_settings.add_project(project_path_str)
        self.save_app_settings()

        return ProjectSettings.load(project_path_str)

    def delete_project(
        self,
        project_path: str | Path,
        *,
        from_disk: bool = False,
    ) -> bool:
        """删除项目。

        Args:
            project_path: 项目根目录路径。
            from_disk: 是否同时从磁盘删除项目文件。

        Returns:
            True 表示删除成功，当前打开的项目不可删除时返回 False。
        """
        project_path_str = str(Path(project_path))

        # 当前打开的项目不可删除
        if self.app_settings.current_project == project_path_str:
            return False

        # 运行根目录绝不允许从磁盘删除
        if from_disk and self.is_app_root(project_path_str):
            LOGGER.warning(f"拒绝从磁盘删除运行根目录 path={project_path_str}")
            return False

        self.app_settings.remove_project(project_path_str)
        self.save_app_settings()

        if from_disk:
            disk_path = Path(project_path_str)
            if disk_path.exists():
                shutil.rmtree(disk_path)

        return True

    def modify_project(
        self,
        project_path: str | Path,
        *,
        task: str | None = None,
        model: str | None = None,
    ) -> ProjectSettings | None:
        """修改项目设置。

        Args:
            project_path: 项目根目录路径。
            task: 新的任务类型（为 None 则不变）。
            model: 新的模型类型（为 None 则不变）。

        Returns:
            更新后的 ProjectSettings 实例，项目无效时返回 None。
        """
        project_path_str = str(Path(project_path))

        if not self.check_project(project_path_str):
            return None

        proj = ProjectSettings.load(project_path_str)

        if task is not None:
            from openly.share.enums.tasks import parse_task_type
            proj.task = parse_task_type(task)

        if model is not None:
            from openly.share.enums.models import ModelType
            try:
                proj.model = ModelType(model)
            except ValueError:
                pass

        proj.save()
        return proj

    def list_projects(self) -> list[ProjectSettings]:
        """获取所有有效项目的设置列表。

        Returns:
            ProjectSettings 列表（自动去重和清理无效路径）。
        """
        projects: list[ProjectSettings] = []
        for p in self.app_settings.valid_projects:
            if self.check_project(p):
                try:
                    projects.append(ProjectSettings.load(p))
                except Exception:
                    LOGGER.exception(f"加载项目设置失败 path={p}")
                    continue
        return projects

    # ── 设置持久化 ────────────────────────────────────

    def save_app_settings(self, file_path: str | Path | None = None) -> None:
        """持久化应用设置到磁盘。

        Args:
            file_path: JSON 文件路径。默认 ROOT / "SETTINGS.json"。
        """
        from dataclasses import asdict
        from openly.share import ROOT, __version__
        from openly.share.file_io import write_json

        file_path = Path(file_path) if file_path else ROOT / "SETTINGS.json"
        self.app_settings.dedupe_projects()
        self.app_settings.version = __version__  # 记录最后写入时的软件版本
        write_json(str(file_path), asdict(self.app_settings))

    def load_app_settings(self, file_path: str | Path | None = None) -> AppSettings:
        """从磁盘加载应用设置。

        Args:
            file_path: JSON 文件路径。默认 ROOT / "SETTINGS.json"。

        Returns:
            加载的 AppSettings 实例。
        """
        from openly.share import ROOT, __version__
        from openly.share.file_io import read_json
        from dataclasses import fields

        file_path = Path(file_path) if file_path else ROOT / "SETTINGS.json"

        if not file_path.exists():
            self.app_settings = AppSettings()
            self.save_app_settings()
            return self.app_settings

        data = read_json(str(file_path))
        settings = AppSettings()

        # 仅应用已声明字段
        field_names = {f.name for f in fields(settings)}
        for k, v in data.items():
            if k in field_names:
                setattr(settings, k, v)

        # 旧文件可能记录历史值（如已废弃的 "OpenLY 3.0.0"、"洛业LY"），
        # 统一刷新为当前版本；数据兼容判断应使用独立的 schema 版本。
        settings.version = __version__

        self.app_settings = settings
        return self.app_settings
