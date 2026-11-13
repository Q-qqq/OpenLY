"""实验纯数据模型 —— 无 Qt 依赖。

负责实验目录的磁盘操作和 YAML 读写。所有方法均为纯 Python，
直接返回操作结果，由上层 ViewModel 解释。

通过 ``init_project(project_path)`` 绑定项目目录，
实验列表缓存于 ``_experiment_names``，CRUD 直接操作实验文件夹。
"""

from __future__ import annotations

import shutil
import time
from pathlib import Path

from openly.share import LOGGER
from openly.share.file_io import read_json, read_yaml, write_json, write_yaml
from openly.share.Pathes import PATHES
from openly.share.ops.paths import increment_path

from openly.modules.experiments.contracts.experiment_settings import ExperimentSettings

_ORDER_FILENAME = "order.json"


class ExperimentModel:
    """实验 CRUD 纯数据模型 —— 管理实验目录和设置文件。

    职责边界：
    - 通过 init_project 绑定项目目录，扫描并缓存实验列表
    - 提供实验的创建、删除、重命名、复制、切换、重排等纯逻辑
    - 持有当前实验的 ExperimentSettings 实例
    - CRUD 操作同步更新缓存的实验名称列表，并通过 order.json 持久化顺序

    无 Qt 依赖。信号由 ``ExperimentViewModel`` 按需发射。
    """

    def __init__(self) -> None:
        """初始化实验模型（不绑定任何项目）。"""
        self._exp_settings: ExperimentSettings = ExperimentSettings()
        self._experiment_names: list[str] = []
        # 当前项目任务；新建实验的默认训练参数按此选择任务预设
        self._task: str = "detect"

    # ═══════════════════════════════════════════════════════
    # 项目绑定
    # ═══════════════════════════════════════════════════════

    def on_project_loaded(self, project_path: str, task: str) -> None:
        """绑定项目目录并扫描实验列表。

        Args:
            project_path: 项目根目录路径。
            task: 项目任务类型（detect / segment / classify 等）。
                  写入 ``_task``，供新建实验套用对应任务预设。
        """
        from openly.share.enums.tasks import canonical_task

        self._task = canonical_task(task) if task else "detect"
        try:
            self._scan()
        except Exception:
            LOGGER.exception(f"实验 Model 项目加载失败 project_path={project_path} task={task}")

    # ═══════════════════════════════════════════════════════
    # 属性
    # ═══════════════════════════════════════════════════════

    @property
    def experiment_names(self) -> list[str]:
        """缓存的实验名称列表（顺序由 order.json 与 CRUD 维护，不做自动排序）。"""
        return self._experiment_names

    @property
    def current_experiment(self) -> str:
        """当前选中的实验名称（即 exp_settings.name）。"""
        return self._exp_settings.name

    @current_experiment.setter
    def current_experiment(self, name: str) -> None:
        self._exp_settings.name = name

    @property
    def exp_settings(self) -> ExperimentSettings:
        """当前实验的设置实例。"""
        return self._exp_settings

    # ═══════════════════════════════════════════════════════
    # 内部
    # ═══════════════════════════════════════════════════════

    def _order_path(self) -> Path:
        return PATHES.get_experiments_root() / _ORDER_FILENAME

    def _save_order(self) -> None:
        """将当前实验顺序写入 order.json。"""
        if not PATHES.project_dir:
            return
        path = self._order_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {"order": list(self._experiment_names)})
        except Exception:
            LOGGER.exception(f"保存实验顺序失败 path={path}")

    def _load_order(self) -> list[str]:
        """从 order.json 读取顺序；文件不存在或无效时返回空列表。"""
        path = self._order_path()
        if not path.exists():
            return []
        try:
            data = read_json(path)
            order = data.get("order", [])
            if isinstance(order, list):
                return [str(n) for n in order]
        except Exception:
            LOGGER.exception(f"读取实验顺序失败 path={path}")
        return []

    def _scan(self) -> None:
        """扫描磁盘目录，刷新实验名称缓存。

        优先按 order.json 恢复顺序；磁盘上新增的实验追加到末尾。
        若实验目录或实验不存在，自动创建。
        """
        if not PATHES.project_dir:
            self._experiment_names = []
            return
        exp_dir = PATHES.get_experiments_root()
        exp_dir.mkdir(parents=True, exist_ok=True)
        discovered = {
            d.name for d in exp_dir.iterdir()
            if d.is_dir() and (d / "SETTINGS.json").exists()
        }
        saved = self._load_order()
        names = [n for n in saved if n in discovered]
        for name in discovered:
            if name not in names:
                names.append(name)
        self._experiment_names = names
        if not self._experiment_names:
            LOGGER.info(f"实验列表为空，自动创建默认实验 project={PATHES.project_dir}")
            self.add_experiment()
        else:
            self._save_order()

    def _exp_path(self, name: str) -> Path:
        return PATHES.get_experiment_dir(name)

    # ═══════════════════════════════════════════════════════
    # 实验设置持久化
    # ═══════════════════════════════════════════════════════

    def _load_settings(self, name: str) -> None:
        """从 YAML 加载实验设置到 ``self._exp_settings``。

        目录名是实验身份的唯一来源；文件内的 ``name`` 字段若过期
        （例如复制后未改写），一律以目录名为准。
        """
        file_path = PATHES.get_experiment_settings_path(name)
        new_settings = ExperimentSettings(name=name)

        if file_path.exists():
            try:
                data = read_yaml(str(file_path))
                for k in new_settings.keys():
                    if k in data:
                        setattr(new_settings, k, data[k])
            except Exception:
                LOGGER.exception(f"加载实验设置失败 name={name} path={file_path}")

        # 目录名覆盖文件内可能过期的 name，避免高亮/重命名落到错误项
        new_settings.name = name

        for field_name in new_settings.keys():
            if hasattr(self._exp_settings, field_name):
                setattr(self._exp_settings, field_name, getattr(new_settings, field_name))

    def save_settings(self) -> None:
        """将 ``self._exp_settings`` 持久化到 YAML。"""
        from dataclasses import asdict

        self._exp_settings.save_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        file_path = PATHES.get_experiment_settings_path(self._exp_settings.name)
        data = {k: v for k, v in asdict(self._exp_settings).items()
                if not k.startswith("_")}
        try:
            write_yaml(str(file_path), data)
        except Exception:
            LOGGER.exception(f"保存实验设置失败 name={self._exp_settings.name} path={file_path}")

    def _write_default_params(self, exp_path: Path) -> None:
        """把当前项目任务的预设写成新实验的训练参数。

        写入失败不回滚实验目录：实验本身已创建成功，训练模块在参数文件
        缺失时会再用同一套默认值生成。

        Args:
            exp_path: 新实验目录（此时 ``PATHES.experiment_dir`` 仍可能指向旧实验）。
        """
        params_path = exp_path / "cfgs" / "params_train.json"
        try:
            from openly.modules.training.contracts.yolo_param_schema import YOLOParamSchema

            values = YOLOParamSchema.default_values_for_task(self._task)
            params_path.parent.mkdir(parents=True, exist_ok=True)
            write_json(params_path, {"values": values})
            LOGGER.info(
                f"写入实验默认参数 task={self._task} path={params_path}"
            )
        except Exception:
            LOGGER.exception(
                f"写入实验默认参数失败 task={self._task} path={params_path}"
            )

    # ═══════════════════════════════════════════════════════
    # CRUD
    # ═══════════════════════════════════════════════════════

    def add_experiment(self, name: str = "") -> str:
        """创建新实验。名称为空则自动生成。

        只落盘新实验目录、SETTINGS 和按项目任务生成的 ``params_train.json``，
        **不**把当前实验切过去。
        若此处提前改写 ``_exp_settings.name``，上层 ``switch_experiment``
        会因同名 early-return，导致 ``PATHES`` 仍指向旧实验。

        Returns:
            新实验名称，失败返回空字符串。
        """
        if not name:
            base = PATHES.get_experiments_root() / "experiment"
            name = Path(increment_path(base, sep="_")).name
        elif self._exp_path(name).exists():
            LOGGER.warning(f"实验名冲突，创建失败 name={name}")
            return ""

        exp_path = self._exp_path(name)
        try:
            exp_path.mkdir(parents=True, exist_ok=True)
        except Exception:
            LOGGER.exception(f"创建实验目录失败 name={name} path={exp_path}")
            return ""

        # 继承当前实验的等级等字段，但独立写入，不改写当前实验身份
        from dataclasses import asdict

        new_settings = ExperimentSettings(
            name=name,
            description="新建实验",
            level=self._exp_settings.level,
            version=self._exp_settings.version,
        )
        new_settings.save_time = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        file_path = PATHES.get_experiment_settings_path(name)
        data = {k: v for k, v in asdict(new_settings).items() if not k.startswith("_")}
        try:
            write_yaml(str(file_path), data)
        except Exception:
            LOGGER.exception(f"创建实验设置失败 name={name} path={file_path}")
            return ""

        self._write_default_params(exp_path)
        self._experiment_names.append(name)
        self._save_order()
        LOGGER.info(f"创建实验成功 name={name}")
        return name

    def remove_experiment(self, name: str) -> bool:
        """删除实验目录并更新缓存。

        调用方应保证不删除当前打开的实验（由 ViewModel 先切换再删）。
        此处仍保留防护，避免误删正在使用的实验目录。
        """
        if name == self._exp_settings.name:
            LOGGER.warning(f"不能删除当前打开的实验 name={name}")
            return False

        exp_path = self._exp_path(name)
        if exp_path.exists():
            try:
                shutil.rmtree(str(exp_path))
            except Exception:
                LOGGER.exception(f"删除实验目录失败 name={name} path={exp_path}")
                return False

        if name in self._experiment_names:
            self._experiment_names.remove(name)
            self._save_order()
        LOGGER.info(f"删除实验成功 name={name}")
        return True

    def rename_experiment(self, old_name: str, new_name: str) -> bool:
        """重命名实验目录并同步 SETTINGS 中的 name。

        只搬磁盘目录、改 SETTINGS / 名称缓存，**不**改写 ``PATHES``。
        若重命名的是当前实验，调用方必须随后
        ``switch_experiment(new_name, force=True)``：此处已把
        ``_exp_settings.name`` 写成新名，不 force 会 early-return，
        训练仍按旧 ``PATHES.experiment_dir`` 写结果。
        """
        if not new_name or new_name == old_name:
            LOGGER.warning(f"重命名实验失败，名称为空或未变更 old={old_name} new={new_name!r}")
            return False

        old_path = self._exp_path(old_name)
        new_path = self._exp_path(new_name)

        if new_path.exists():
            LOGGER.warning(f"重命名实验失败，目标已存在 old={old_name} new={new_name}")
            return False

        if old_path.exists():
            try:
                old_path.rename(new_path)
            except Exception:
                LOGGER.exception(f"重命名实验目录失败 old={old_name} new={new_name}")
                return False

        is_current = self._exp_settings.name == old_name
        if is_current:
            self._exp_settings.name = new_name
            # 目录已搬走，按新名落盘，避免 SETTINGS 仍写着旧实验名
            self.save_settings()
        else:
            self._sync_settings_name(new_name)

        if old_name in self._experiment_names:
            idx = self._experiment_names.index(old_name)
            self._experiment_names[idx] = new_name
            self._save_order()
        LOGGER.info(f"重命名实验成功 old={old_name} new={new_name}")
        return True

    def _sync_settings_name(self, name: str) -> None:
        """把 SETTINGS.json 里的 name 改成与目录名一致。

        用于非当前实验的重命名：不能走 ``save_settings()``，那会把当前
        实验的整份设置写进被改名实验的文件。
        """
        settings_path = PATHES.get_experiment_settings_path(name)
        if not settings_path.exists():
            return
        try:
            data = read_yaml(str(settings_path))
            data["name"] = name
            write_yaml(str(settings_path), data)
        except Exception:
            LOGGER.exception(f"更新重命名实验设置失败 name={name} path={settings_path}")

    def reorder_experiments(self, names: list[str]) -> bool:
        """按给定顺序重排实验列表并持久化。

        Args:
            names: 与当前实验集合相同的新顺序。

        Returns:
            成功返回 True。
        """
        if sorted(names) != sorted(self._experiment_names):
            LOGGER.warning(
                f"重排实验失败，名称集合不一致 "
                f"current={self._experiment_names} new={names}"
            )
            return False
        self._experiment_names = list(names)
        self._save_order()
        LOGGER.info(f"重排实验成功 count={len(names)}")
        return True

    def switch_experiment(self, name: str) -> bool:
        """切换到指定实验，加载其设置。"""
        exp_path = self._exp_path(name)
        if not exp_path.exists():
            LOGGER.warning(f"切换实验失败，目录不存在 name={name} path={exp_path}")
            return False

        self._load_settings(name)
        LOGGER.info(f"切换实验成功 name={name}")
        return True

    def copy_experiment(self, source_name: str, target_name: str) -> bool:
        """复制实验目录到指定目标实验。

        Args:
            source_name: 源实验名称。
            target_name: 目标实验名称（由调用方通过 ``increment_path`` 生成）。

        Returns:
            成功返回 True。
        """
        source_path = self._exp_path(source_name)
        target_path = self._exp_path(target_name)

        if not source_path.exists():
            LOGGER.warning(f"复制实验失败，源目录不存在 name={source_name} path={source_path}")
            return False
        if target_path.exists():
            LOGGER.warning(f"复制实验失败，目标已存在 tgt={target_name} path={target_path}")
            return False

        try:
            shutil.copytree(str(source_path), str(target_path))
        except Exception:
            LOGGER.exception(f"复制实验目录失败 src={source_name} tgt={target_name}")
            return False

        settings_path = PATHES.get_experiment_settings_path(target_name)
        if settings_path.exists():
            try:
                data = read_yaml(str(settings_path))
                # 必须改写 name，否则切换到副本时会按源实验名恢复列表高亮
                data["name"] = target_name
                data["description"] = f"{source_name}的复制实验"
                data["time"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                write_yaml(str(settings_path), data)
            except Exception:
                LOGGER.exception(f"更新复制实验设置失败 src={source_name} tgt={target_name}")

        # 插入到被复制实验正下方，而不是追加到列表末尾
        if source_name in self._experiment_names:
            idx = self._experiment_names.index(source_name) + 1
            self._experiment_names.insert(idx, target_name)
        else:
            self._experiment_names.append(target_name)
        self._save_order()
        LOGGER.info(f"复制实验成功 src={source_name} tgt={target_name}")
        return True
