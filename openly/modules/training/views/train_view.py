"""训练面板 View —— 科技感指标监控面板。

遵循 MVVM 原则：
- View 持有所有控件和图表
- ViewModel 通过 Signal 发射数据，View 在槽中更新控件
- ViewModel 不持有任何 widget 引用

UI 由 trainQT_ui.py 纯代码构建。
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QButtonGroup, QPushButton, QWidget

from openly.ui.framework.dialogs import MessageDialog
from openly.modules.training.viewmodels.param_schema_vm import ParamSchemaViewModel
from openly.modules.training.viewmodels.training_vm import TrainingViewModel
from openly.modules.training.views import trainQT_ui
from openly.modules.training.views.param_schema_dialog import ParamSchemaDialog
from openly.modules.training.views.yoloe_prompt_view import YoloePromptView

# 任务 → 可见曲线按钮（objectName 后缀，与 QButtonGroup id 映射）
# 公共：loss / val_loss / rates；检测系：P/R/mAP；分类：accuracy；语义：miou
_TASK_CURVE_KEYS: dict[str, tuple[str, ...]] = {
    "detect": ("loss", "val_loss", "precision", "recall", "map", "rates"),
    "obb": ("loss", "val_loss", "precision", "recall", "map", "rates"),
    "segment": ("loss", "val_loss", "precision", "recall", "map", "rates"),
    "yoloe": ("loss", "val_loss", "precision", "recall", "map", "rates"),
    "pose": ("loss", "val_loss", "precision", "recall", "map", "rates"),
    "world": ("loss", "val_loss", "precision", "recall", "map", "rates"),
    "classify": ("loss", "val_loss", "accuracy", "rates"),
    "semantic": ("loss", "val_loss", "miou", "rates"),
}
_DEFAULT_CURVE_KEYS = _TASK_CURVE_KEYS["detect"]


class TrainView(QWidget):
    """训练面板 View —— 自包含的指标监控面板。

    指标区使用 QStackedWidget 容纳多页 PgPlotWidget，
    通过右侧按钮切换显示；按钮集合随任务类型显隐。
    """

    def __init__(
        self,
        view_model: TrainingViewModel,
        parent: QWidget | None = None,
    ) -> None:
        """初始化训练面板 View。

        Args:
            view_model: 训练 ViewModel 实例。
            parent: 父控件。
        """
        super().__init__(parent)
        self.vm: TrainingViewModel = view_model

        # 按 split 分别缓存的混淆矩阵
        self._train_confusion: dict | None = None
        self._val_confusion: dict | None = None

        # 训练 / 独立验证 / 预测按钮状态
        self._training_active: bool = False
        self._val_active: bool = False
        self._predict_active: bool = False
        self._stopping: bool = False
        # 最近一次验证卡片数据（语言切换时重刷文案）
        self._last_val_card: dict | None = None
        # 指标全量初始化拆帧令牌（新请求作废未完成的旧泵）
        self._metrics_init_token: int = 0

        # 1. 构建 UI
        self.ui = trainQT_ui.Ui_TrainPanel()
        self.ui.setupUi(self)

        # 2. 连接信号
        self._connect()

        # 3. 加载混淆矩阵初始状态
        self._on_conf_nav_toggled()

    # ═══════════════════════════════════════════════════════
    # 信号连接
    # ═══════════════════════════════════════════════════════

    def _connect(self) -> None:
        """UI 控件 → View 逻辑；ViewModel Signal → View 更新。"""
        ui = self.ui
        vm = self.vm

        # ── 操作按钮 → View 弹参数框后委托 VM ──
        ui.Train_pb.clicked.connect(self._on_train_clicked)
        ui.Val_pb.clicked.connect(self._on_val_clicked)
        ui.Predict_pb.clicked.connect(self._on_predict_clicked)
        ui.Export_pb.clicked.connect(lambda: self._run_with_params("export"))

        # ── 操作进行中 → 禁用按钮，防止重复点击 ──
        vm.busy_changed.connect(self._set_actions_enabled)

        # ── 训练 / 独立验证 / 预测进行中 → 对应按钮切换为停止 ──
        vm.training_active.connect(self._on_training_active_changed)
        vm.val_active.connect(self._on_val_active_changed)
        vm.predict_active.connect(self._on_predict_active_changed)

        # ── ViewModel Signal → 统一指标更新 ──
        vm.metrics_init_requested.connect(self._on_metrics_init)
        vm.metrics_updated.connect(self._on_metrics_updated)

        # ── ViewModel Signal → 训练损失（独立于验证指标，每个 epoch 即时更新） ──
        vm.training_loss_updated.connect(self._on_training_loss_updated)

        # ── ViewModel Signal → 验证损失（独立曲线，训练中验证完成时更新） ──
        vm.validation_loss_updated.connect(self._on_validation_loss_updated)

        # ── ViewModel Signal → 进度条 ──
        vm.progress_updated.connect(self._on_train_progress)
        vm.val_progress_updated.connect(self._on_val_progress)

        # ── ViewModel Signal → 日志 ──
        vm.log_message.connect(self._on_log_message)

        # ── 混淆矩阵切换按钮 ──
        ui.ConfTrain_pb.toggled.connect(self._on_conf_nav_toggled)
        ui.ConfVal_pb.toggled.connect(self._on_conf_nav_toggled)

        # ── 指标切换按钮组（QButtonGroup 互斥；id = stacked index） ──
        self._metrics_btn_group = QButtonGroup(self)
        self._metrics_btn_group.setExclusive(True)
        self._curve_btn_by_key: dict[str, QPushButton] = {
            "loss": ui.metrics_loss_pb,
            "val_loss": ui.metrics_val_loss_pb,
            "precision": ui.metrics_precision_pb,
            "recall": ui.metrics_recall_pb,
            "map": ui.metrics_map_pb,
            "rates": ui.metrics_rates_pb,
            "accuracy": ui.metrics_accuracy_pb,
            "miou": ui.metrics_miou_pb,
        }
        self._metrics_btn_group.addButton(ui.metrics_loss_pb, 0)
        self._metrics_btn_group.addButton(ui.metrics_val_loss_pb, 1)
        self._metrics_btn_group.addButton(ui.metrics_precision_pb, 2)
        self._metrics_btn_group.addButton(ui.metrics_recall_pb, 3)
        self._metrics_btn_group.addButton(ui.metrics_map_pb, 4)
        self._metrics_btn_group.addButton(ui.metrics_rates_pb, 5)
        self._metrics_btn_group.addButton(ui.metrics_accuracy_pb, 6)
        self._metrics_btn_group.addButton(ui.metrics_miou_pb, 7)
        self._metrics_btn_group.buttonClicked.connect(self._on_metric_switched)
        vm.task_changed.connect(self._apply_task_curve_ui)
        self._apply_task_curve_ui(self.vm.task)

    # ═══════════════════════════════════════════════════════
    # 操作按钮状态
    # ═══════════════════════════════════════════════════════

    def _set_actions_enabled(self, busy: bool) -> None:
        """操作进行中禁用 Export；Train/Val/Predict 由各自 active 信号管理。

        进行中对应按钮保持可用（切换为「停止」）。

        Args:
            busy: True=操作进行中, False=操作结束。
        """
        enabled = not busy
        self.ui.Export_pb.setEnabled(enabled)
        if not self._predict_active:
            self.ui.Predict_pb.setEnabled(enabled)
        if not self._val_active:
            self.ui.Val_pb.setEnabled(enabled)
        if not self._training_active:
            self.ui.Train_pb.setEnabled(enabled)

    def _on_training_active_changed(self, active: bool) -> None:
        """训练开始/结束 → 切换 Train 按钮文本和状态。

        Args:
            active: True=训练开始, False=训练结束。
        """
        self._training_active = active
        self._stopping = False
        self.ui.Train_pb.setText(self.tr("停止") if active else self.tr("训练"))
        self.ui.Train_pb.setEnabled(True)

    def _on_val_active_changed(self, active: bool) -> None:
        """独立验证开始/结束 → 切换 Val 按钮文本和状态。

        Args:
            active: True=验证开始, False=验证结束。
        """
        self._val_active = active
        self._stopping = False
        self.ui.Val_pb.setText(self.tr("停止") if active else self.tr("验证"))
        self.ui.Val_pb.setEnabled(True)

    def _on_predict_active_changed(self, active: bool) -> None:
        """预测开始/结束 → 切换 Predict 按钮文本和状态。

        Args:
            active: True=预测开始, False=预测结束。
        """
        self._predict_active = active
        self._stopping = False
        self.ui.Predict_pb.setText(self.tr("停止") if active else self.tr("预测"))
        self.ui.Predict_pb.setEnabled(True)

    def _on_train_clicked(self) -> None:
        """Train 按钮点击：训练时→停止，空闲时→训练。"""
        if self._stopping:
            return  # 正在停止中，按钮已禁用
        if self._training_active:
            # 训练中 → 请求停止
            self._stopping = True
            self.ui.Train_pb.setEnabled(False)
            self.vm.stop_training()
        else:
            self._run_with_params("train")

    def _on_val_clicked(self) -> None:
        """Val 按钮点击：独立验证中→停止，空闲时→验证。"""
        if self._stopping:
            return
        if self._val_active:
            self._stopping = True
            self.ui.Val_pb.setEnabled(False)
            self.vm.stop_validation()
        else:
            self._run_with_params("val")

    def _on_predict_clicked(self) -> None:
        """Predict 按钮点击：预测中→停止，空闲时→预测。"""
        if self._stopping:
            return
        if self._predict_active:
            self._stopping = True
            self.ui.Predict_pb.setEnabled(False)
            self.vm.stop_prediction()
        else:
            self._run_with_params("predict")

    def _run_with_params(self, param_group: str) -> None:
        """弹出参数配置对话框，确认后委托 VM 保存并启动操作。

        Args:
            param_group: 参数分组（train/val/predict/export）。
        """
        if not self.vm.prepare_param_dialog(param_group):
            return
        pvm = ParamSchemaViewModel(
            self.vm.param_schema,
            param_group=param_group,
            task=self.vm.task,
            level=self.vm.level,
        )
        dialog = ParamSchemaDialog(pvm, parent=self)
        if dialog.exec():
            if param_group in ("predict", "export") and not self._confirm_yoloe_prompt(param_group):
                self.vm.on_params_confirmed(param_group, pvm.level, save_only=True)
                return
            self.vm.on_params_confirmed(param_group, pvm.level, save_only=False)
        elif dialog.save_on_cancel:
            self.vm.on_params_confirmed(param_group, pvm.level, save_only=True)

    def _confirm_yoloe_prompt(self, param_group: str) -> bool:
        """YOLOE 任务在预测/导出前弹出示例设置界面。

        Args:
            param_group: ``predict`` 或 ``export``。

        Returns:
            True 表示可以启动。非 yoloe 任务直接返回 True。
            用户取消或 visual 未选图时返回 False。
        """
        if self.vm.task != "yoloe":
            return True
        picker = YoloePromptView(self.vm.task, parent=self)
        if not picker.exec():
            return False
        mode = picker.selected_mode()
        paths = picker.selected_paths() if mode == "visual" else []
        if mode == "visual" and not paths:
            title = self.tr("无法导出") if param_group == "export" else self.tr("无法预测")
            MessageDialog.warning(
                self, title, self.tr("请至少选择一张带标注的图像"),
            )
            return False
        self.vm.set_yoloe_prompt(mode, paths)
        return True

    # ═══════════════════════════════════════════════════════
    # 指标切换 / 任务相关 UI
    # ═══════════════════════════════════════════════════════

    def _on_metric_switched(self, btn: QPushButton) -> None:
        """指标切换按钮点击 → QStackedWidget 切换页面。

        QButtonGroup 保证互斥，buttonClicked 仅在按钮被选中时触发。
        """
        self.ui.metrics_stacked.setCurrentIndex(
            self._metrics_btn_group.id(btn)
        )

    def _apply_task_curve_ui(self, task: str) -> None:
        """按任务显隐曲线按钮，并同步验证结果卡片标签。

        Args:
            task: 任务类型（detect / classify / semantic 等）。
        """
        visible = set(_TASK_CURVE_KEYS.get(task, _DEFAULT_CURVE_KEYS))
        for key, btn in self._curve_btn_by_key.items():
            btn.setVisible(key in visible)

        # 当前选中按钮被隐藏时回退到训练损失页
        checked = self._metrics_btn_group.checkedButton()
        if checked is None or not checked.isVisible():
            self.ui.metrics_loss_pb.setChecked(True)
            self.ui.metrics_stacked.setCurrentIndex(0)

        self._apply_val_card_labels(task)

    def _apply_val_card_labels(self, task: str) -> None:
        """按任务设置验证结果卡片的占位标签文案。

        Args:
            task: 任务类型。
        """
        ui = self.ui
        self._last_val_card = None
        if task == "classify":
            ui.val_map_l.setText("Top1: -")
            ui.val_precision_l.setText("Top5: -")
            ui.val_recall_l.setVisible(False)
            ui.val_f1_l.setVisible(False)
        elif task == "semantic":
            ui.val_map_l.setText("mIoU: -")
            ui.val_precision_l.setText("PixAcc: -")
            ui.val_recall_l.setVisible(False)
            ui.val_f1_l.setVisible(False)
        else:
            ui.val_map_l.setText("mAP@0.5: -")
            ui.val_precision_l.setText("Precision: -")
            ui.val_recall_l.setVisible(True)
            ui.val_recall_l.setText("Recall: -")
            ui.val_f1_l.setVisible(True)
            ui.val_f1_l.setText("F1: -")
        ui.val_overkill_l.setText(self.tr("过杀率: %1").replace("%1", "-"))
        ui.val_miss_l.setText(self.tr("漏检率: %1").replace("%1", "-"))

    def _update_val_card(self, data: dict) -> None:
        """用指标字典刷新验证结果卡片（文案随任务变化）。

        Args:
            data: ``build_val_metrics_dict`` 返回的统一指标字典。
        """
        ui = self.ui
        task = self.vm.task
        self._last_val_card = data
        if task == "classify":
            ui.val_map_l.setText(f"Top1: {data.get('accuracy_top1', 0):.4f}")
            ui.val_precision_l.setText(f"Top5: {data.get('accuracy_top5', 0):.4f}")
            ui.val_recall_l.setVisible(False)
            ui.val_f1_l.setVisible(False)
        elif task == "semantic":
            ui.val_map_l.setText(f"mIoU: {data.get('miou_scalar', 0):.4f}")
            ui.val_precision_l.setText(
                f"PixAcc: {data.get('pixel_acc_scalar', 0):.4f}"
            )
            ui.val_recall_l.setVisible(False)
            ui.val_f1_l.setVisible(False)
        else:
            ui.val_map_l.setText(f"mAP@0.5: {data.get('map_scalar', 0):.4f}")
            ui.val_precision_l.setText(
                f"Precision: {data.get('precision_scalar', 0):.4f}"
            )
            ui.val_recall_l.setVisible(True)
            ui.val_recall_l.setText(f"Recall: {data.get('recall_scalar', 0):.4f}")
            ui.val_f1_l.setVisible(True)
            ui.val_f1_l.setText(f"F1: {data.get('f1', 0):.4f}")
        ui.val_overkill_l.setText(
            self.tr("过杀率: %1").replace(
                "%1", f"{data.get('overkill_rate', 0):.1%}",
            )
        )
        ui.val_miss_l.setText(
            self.tr("漏检率: %1").replace(
                "%1", f"{data.get('miss_rate', 0):.1%}",
            )
        )

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：指标初始化
    # ═══════════════════════════════════════════════════════

    def _on_metrics_init(self, data: dict) -> None:
        """从 VM 获取历史指标并分帧初始化各指标图表。

        每帧只绑一张图 / 一块摘要，把事件循环让回 UI，避免实验切换时主线程长时间卡住。

        Args:
            data: {"train_loss": {epoch: {loss}}, "val_loss": {...},
                   "metrics": 各类别嵌套有序列表,
                   "summary": {最后 epoch 或 split: 完整指标条目}}。
        """
        self._metrics_init_token += 1
        token = self._metrics_init_token
        self._apply_task_curve_ui(self.vm.task)

        ui = self.ui
        train_loss: dict = data.get("train_loss", {})
        val_loss: dict = data.get("val_loss", {})
        curves = self._transpose_metrics(data.get("metrics", {}))

        steps: list[Callable[[], None]] = [
            lambda: ui.metrics_loss_plot.load_data(train_loss),
            lambda: ui.metrics_val_loss_plot.load_data(val_loss),
            lambda: ui.metrics_map_plot.load_data(curves["map"]),
            lambda: ui.metrics_precision_plot.load_data(curves["precision"]),
            lambda: ui.metrics_recall_plot.load_data(curves["recall"]),
            lambda: ui.metrics_rates_plot.load_data(curves["rates"]),
            lambda: ui.metrics_accuracy_plot.load_data(curves["accuracy"]),
            lambda: ui.metrics_miou_plot.load_data(curves["miou"]),
            lambda: self._apply_metrics_summary(data.get("summary", {})),
        ]
        self._pump_metrics_init_steps(steps, token, 0)

    def _pump_metrics_init_steps(
        self,
        steps: list[Callable[[], None]],
        token: int,
        index: int,
    ) -> None:
        """按帧执行指标初始化步骤；新的 init 请求会作废旧泵。"""
        if token != self._metrics_init_token:
            return
        if index >= len(steps):
            return
        steps[index]()
        QTimer.singleShot(
            0,
            lambda: self._pump_metrics_init_steps(steps, token, index + 1),
        )

    def _apply_metrics_summary(self, summary: dict) -> None:
        """应用验证摘要卡片与混淆矩阵（指标初始化最后一帧）。"""
        if not summary:
            self._show_current_confusion()
            return

        epoch_entries: dict[int, dict] = {}
        split_entries: dict[str, dict] = {}
        for key_str, entry in summary.items():
            try:
                epoch_entries[int(key_str)] = entry
            except ValueError:
                # 独立验证条目 —— 按 split 索引，不进入 epoch 曲线
                split_entries[key_str] = entry

        # ── 验证结果卡片：优先 split 条目（独立验证最新），回退最后一个 epoch ──
        card_entry: dict | None = None
        if split_entries:
            card_entry = (
                split_entries.get("val")
                or split_entries.get("train")
                or next(iter(split_entries.values()))
            )
        elif epoch_entries:
            card_entry = epoch_entries[max(epoch_entries)]

        if card_entry:
            self._update_val_card(card_entry)
        else:
            self._apply_val_card_labels(self.vm.task)

        # ── 混淆矩阵：train/val 各自独立更新自己的 split 条目；缺失时
        #    仅当最后一个 epoch 条目的 split 匹配时才回退（不交叉回退） ──
        last_entry = epoch_entries[max(epoch_entries)] if epoch_entries else None
        last_split = last_entry.get("split", "val") if last_entry else None
        last_conf = last_entry.get("confusion") if last_entry else None
        train_conf = (
            split_entries.get("train", {}).get("confusion")
            or (last_conf if last_split == "train" else None)
        )
        val_conf = (
            split_entries.get("val", {}).get("confusion")
            or (last_conf if last_split == "val" else None)
        )
        if train_conf:
            self._train_confusion = train_conf
        if val_conf:
            self._val_confusion = val_conf
        self._show_current_confusion()

    @staticmethod
    def _transpose_metrics(metrics: dict) -> dict[str, dict[int, dict]]:
        """将嵌套有序列表转置为 {index: {指标名: 值}}，供各曲线图加载。

        Args:
            metrics: {"map": {指标名: [值...]}, "precision": {...}, ...}。

        Returns:
            各类别转置字典；rates 的指标名映射为中文（过杀率/漏检率），
            且将 0~1 比例转为百分数（与结果卡片 ``%.1%`` 同量纲）。
        """
        def _transpose(
            category: dict,
            labels: dict | None = None,
            *,
            as_percent: bool = False,
        ) -> dict[int, dict]:
            result: dict[int, dict] = {}
            for name, values in category.items():
                label = labels.get(name, name) if labels else name
                for i, value in enumerate(values):
                    if value is not None:
                        v = float(value) * 100.0 if as_percent else value
                        result.setdefault(i, {})[label] = v
            return result

        return {
            "map": _transpose(metrics.get("map", {})),
            "precision": _transpose(metrics.get("precision", {})),
            "recall": _transpose(metrics.get("recall", {})),
            "accuracy": _transpose(metrics.get("accuracy", {})),
            "miou": _transpose(metrics.get("miou", {})),
            "rates": _transpose(
                metrics.get("rates", {}),
                {"overkill_rate": "过杀率", "miss_rate": "漏检率"},
                as_percent=True,
            ),
        }

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：训练损失
    # ═══════════════════════════════════════════════════════

    def _on_training_loss_updated(self, data: dict) -> None:
        """训练损失更新 → 损失曲线。

        独立于验证指标，每个 epoch 结束时即时触发，
        不需要等待验证完成。

        Args:
            data: {"epoch": int, "loss": {loss_name: value}}。
        """
        epoch = data.get("epoch", 0)
        loss = data.get("loss")
        if loss:
            self.ui.metrics_loss_plot.add_data(epoch, loss)

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：验证损失
    # ═══════════════════════════════════════════════════════

    def _on_validation_loss_updated(self, data: dict) -> None:
        """验证损失更新 → 验证损失曲线。

        仅在训练中验证完成后触发，独立验证不计算 loss。
        与训练损失曲线分离，通过 "▽ VL" 按钮切换查看。

        Args:
            data: {"epoch": int, "loss": {val/loss_name: value}}。
        """
        epoch = data.get("epoch", 0)
        loss = data.get("loss")
        if loss:
            self.ui.metrics_val_loss_plot.add_data(epoch, loss)

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：统一指标更新
    # ═══════════════════════════════════════════════════════

    def _on_metrics_updated(self, data: dict) -> None:
        """统一处理验证完成后的所有指标更新。

        训练和独立验证均触发，通过 ``is_training`` 与 ``epoch`` 字段区分行为：
        - 始终更新验证结果卡片
        - is_training=True 且 epoch≥0 → 更新训练曲线
        - 始终更新混淆矩阵
        - 独立验证（epoch=-1，含 final_eval）只更新卡片与混淆矩阵

        Args:
            data: 统一指标字典，字段见 VM 的 ``metrics_updated`` 信号。
        """
        ui = self.ui
        epoch = data.get("epoch", 0)
        is_training = data.get("is_training", False)
        split = data.get("split", "val")

        # ── 验证结果卡片（训练和独立验证都更新） ──
        self._update_val_card(data)

        # ── 训练曲线（仅训练 epoch 更新；独立验证 epoch=-1 不进入曲线，
        #    否则训练结束时的 final_eval 会把 -1 点追加到曲线末尾） ──
        if is_training and epoch >= 0:
            mAP = data.get("map")
            if mAP:
                ui.metrics_map_plot.add_data(epoch, mAP)
            precision = data.get("precision")
            if precision:
                ui.metrics_precision_plot.add_data(epoch, precision)
            recall = data.get("recall")
            if recall:
                ui.metrics_recall_plot.add_data(epoch, recall)
            accuracy = data.get("accuracy")
            if accuracy:
                ui.metrics_accuracy_plot.add_data(epoch, accuracy)
            miou = data.get("miou")
            if miou:
                ui.metrics_miou_plot.add_data(epoch, miou)
            # 曲线用百分数，与结果卡片 ``过杀率: 0.6%`` 同量纲（存储仍为 0~1）
            ui.metrics_rates_plot.add_data(epoch, {
                "过杀率": float(data.get("overkill_rate", 0) or 0) * 100.0,
                "漏检率": float(data.get("miss_rate", 0) or 0) * 100.0,
            })

        # ── 混淆矩阵（训练和独立验证都更新） ──
        confusion = data.get("confusion")
        if confusion:
            if split == "train":
                self._train_confusion = confusion
                self.ui.ConfTrain_pb.setChecked(True)
            else:
                self._val_confusion = confusion
                self.ui.ConfVal_pb.setChecked(True)
            self._show_current_confusion()

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：进度条
    # ═══════════════════════════════════════════════════════

    def _on_train_progress(self, data: dict) -> None:
        """训练进度更新 → 训练进度条。

        训练实际开始时 VM 发射 current=0，此时清空旧图表。
        文本同时显示 epochIndex/epochNum 与 batch 进度。
        """
        current = data.get("current", 0)
        total = data.get("total", 0)
        remaining = data.get("remaining", "-:-:-")
        epoch = data.get("epoch", 0)
        epoch_num = data.get("epoch_num", 0)
        if current == 0:
            self._reset_val_card()
        bar = self.ui.Train_progressbar
        bar.setMaximum(max(total, 1))
        bar.setValue(current)

        epoch_text = f"{epoch + 1}/{epoch_num}" if epoch_num > 0 else ""
        batch_text = f"{current}/{total}" if total > 0 else ""
        suffix = f"  剩余 {remaining}" if remaining and remaining != "-:-:-" else ""
        prefix = "  ".join(part for part in (epoch_text, batch_text) if part)
        bar.setFormat(f"{prefix}{suffix}  %p%" if prefix else "%p%")

    def _on_val_progress(self, current: int, total: int) -> None:
        """验证/预测进度更新 → 验证进度条。"""
        bar = self.ui.Val_progressbar
        bar.setMaximum(max(total, 1))
        bar.setValue(current)
        if total <= 0:
            bar.setFormat("%p%")
        else:
            bar.setFormat(f"{current}/{total}  %p%")

    def _show_current_confusion(self) -> None:
        """根据当前选中的 tab 加载对应的混淆矩阵。"""
        if self.ui.ConfTrain_pb.isChecked():
            conf = self._train_confusion
        else:
            conf = self._val_confusion
        if conf:
            self.ui.confusion_label.load_confusion_matrix(
                conf.get("matrix", []),
                conf.get("names", []),
            )
        else:
            self.ui.confusion_label.clear()

    def _reset_val_card(self) -> None:
        """训练开始时重置验证结果卡片 + 清空所有图表。"""
        ui = self.ui
        self._apply_val_card_labels(self.vm.task)

        # ── 清空所有图表 ──
        ui.metrics_loss_plot._reset_plot()
        ui.metrics_precision_plot._reset_plot()
        ui.metrics_recall_plot._reset_plot()
        ui.metrics_map_plot._reset_plot()
        ui.metrics_rates_plot._reset_plot()
        ui.metrics_val_loss_plot._reset_plot()
        ui.metrics_accuracy_plot._reset_plot()
        ui.metrics_miou_plot._reset_plot()

        # ── 清空混淆矩阵 ──
        self._train_confusion = None
        self._val_confusion = None
        ui.confusion_label.clear()

    def _on_conf_nav_toggled(self, checked: bool = True) -> None:
        """混淆矩阵训练集/验证集切换按钮互斥，并加载对应矩阵。

        Args:
            checked: 按钮是否被选中。
        """
        ui = self.ui
        if checked:
            # 当前按钮被选中 → 取消另一个
            if self.sender() is ui.ConfTrain_pb:
                ui.ConfVal_pb.setChecked(False)
            else:
                ui.ConfTrain_pb.setChecked(False)
        # 保证至少有一个选中（点击已选中按钮导致两个都不选时回退）
        if not ui.ConfTrain_pb.isChecked() and not ui.ConfVal_pb.isChecked():
            ui.ConfTrain_pb.setChecked(True)
        self._show_current_confusion()

    # ═══════════════════════════════════════════════════════
    # VM Signal 槽：日志
    # ═══════════════════════════════════════════════════════

    def _on_log_message(self, level: str, message: str) -> None:
        """日志消息 → 终端日志控件。"""
        if level in ("PROGRESS", "PROGRESS_DONE"):
            self.ui.train_log_f.update_progress(
                message, done=level == "PROGRESS_DONE",
            )
            return
        self.ui.train_log_f.append(level, message)

    # ═══════════════════════════════════════════════════════
    # 语言切换
    # ═══════════════════════════════════════════════════════

    def retranslate(self) -> None:
        """按当前语言刷新静态 UI 与动态按钮/指标文案。"""
        self.ui.retranslateUi(self)
        self.ui.Train_pb.setText(
            self.tr("停止") if self._training_active else self.tr("训练")
        )
        self.ui.Val_pb.setText(
            self.tr("停止") if self._val_active else self.tr("验证")
        )
        self.ui.Predict_pb.setText(
            self.tr("停止") if self._predict_active else self.tr("预测")
        )
        if self._last_val_card is not None:
            self._update_val_card(self._last_val_card)
        else:
            self._apply_val_card_labels(self.vm.task)
