"""YoloModel ultralytics 回调桥接 —— callback → Qt Signal / MetricsModel。"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from openly.share import LOGGER
from openly.share.file_io import read_yaml, write_yaml

if TYPE_CHECKING:
    from openly.modules.training.models.yolo.ultralytics import YOLO, RTDETR
    from openly.modules.training.models.yolo.ultralytics.engine.exporter import Exporter
    from openly.modules.training.models.yolo.ultralytics.engine.predictor import BasePredictor
    from openly.modules.training.models.yolo.ultralytics.engine.trainer import BaseTrainer
    from openly.modules.training.models.yolo.ultralytics.engine.validator import BaseValidator


class YoloCallbackMixin:
    """将 ultralytics 引擎阶段性事件转发为 ``TrainModel`` 信号。"""

    # 按过杀率 + 漏检率另存的权重，与 mAP 最优的 best.pt 并列
    _RATE_CHECKPOINT_NAME = "best_rate.pt"

    @staticmethod
    def _metrics_obj_to_dict(metrics_obj: Any) -> dict[str, Any]:
        """将 ultralytics 指标对象转换为普通字典。

        ultralytics 的 validator.metrics 是 DetMetrics /
        SegmentMetrics / PoseMetrics / ClassifyMetrics 等对象，
        并非普通 dict。此方法通过 results_dict 属性统一提取为 dict。

        Args:
            metrics_obj: ultralytics 指标对象或普通字典。

        Returns:
            指标名 → 值的字典。入参为空时返回空字典。
        """
        if metrics_obj is None:
            return {}
        if isinstance(metrics_obj, dict):
            return metrics_obj
        if hasattr(metrics_obj, "results_dict"):
            return metrics_obj.results_dict
        return {}

    def _wire_callbacks(self, model: YOLO | RTDETR) -> None:
        """将 ultralytics 回调桥接到 TrainModel 信号。

        在每次 train/val/predict/export 前调用，
        将 ultralytics 引擎的阶段性事件转发为 Qt 信号。

        Args:
            model: 已加载的 YOLO/RTDETR 模型实例。
        """
        # ── 训练 ──
        model.add_callback(
            "on_pretrain_routine_start", self._cb_pretrain_routine_start,
        )
        model.add_callback("on_train_start", self._cb_train_start)
        model.add_callback("on_train_epoch_start", self._cb_train_epoch_start)
        model.add_callback("on_train_epoch_end", self._cb_train_epoch_end)
        model.add_callback("on_train_batch_start", self._cb_train_batch_start)
        model.add_callback("on_train_batch_end", self._cb_train_batch_end)
        model.add_callback("on_train_end", self._cb_train_end)
        # ── fit（train+val 循环级别，训练中验证指标在此更新） ──
        model.add_callback("on_fit_epoch_end", self._cb_fit_epoch_end)
        # ── 验证 ──
        model.add_callback("on_val_start", self._cb_val_start)
        model.add_callback("on_val_batch_start", self._cb_val_batch_start)
        model.add_callback("on_val_batch_end", self._cb_val_batch_end)
        model.add_callback("on_val_end", self._cb_val_end)
        # ── 预测 ──
        model.add_callback("on_predict_start", self._cb_predict_start)
        model.add_callback("on_predict_batch_start", self._cb_predict_batch_start)
        model.add_callback("on_predict_end", self._cb_predict_end)
        # ── 导出 ──
        model.add_callback("on_export_start", self._cb_export_start)
        model.add_callback("on_export_end", self._cb_export_end)

    # ── 训练回调 ──────────────────────────────────

    def _cb_pretrain_routine_start(self, trainer: BaseTrainer) -> None:
        """训练前：将 ``data['val']`` 对齐到 ``args.split``（不写盘）。

        ultralytics ``BaseTrainer`` 在 ``get_dataset()`` 之后，部分路径仍读
        ``data['val']``；classify 无 yaml、detect 也不应改写 ``dataset.yaml``。
        在 ``on_pretrain_routine_start`` 包装 ``get_dataset``，于返回后把
        ``val`` 指到 ``train``（``split=train`` 或无可用 val 时）。
        """
        split = getattr(trainer.args, "split", "val")
        original_get_dataset = trainer.get_dataset

        def _get_dataset_with_split():
            data = original_get_dataset()
            train_path = data.get("train")
            if not train_path:
                return data
            # split=train，或无可用 val（含 hook 回退后 split 已是 train）
            if split == "train" or not data.get("val"):
                if data.get("val") != train_path:
                    LOGGER.info(
                        f"训练验证集对齐为 train split={split} path={train_path}"
                    )
                data["val"] = train_path
            return data

        trainer.get_dataset = _get_dataset_with_split

    def _cb_train_start(self, trainer: BaseTrainer) -> None:
        if self._stop_requested:
            trainer.stop = True  # interrupt() 在 on_train_start 之前被调用，补设 stop
        # loss_names 在首个 batch 才由 criterion 填充，此处可能仍为空
        self._train_loss_names = tuple(trainer.loss_names)
        self._metrics_model.clear()
        self._reset_rate_checkpoint(trainer)
        self.training_started.emit(trainer.epochs)

    def _cb_train_epoch_start(self, trainer: BaseTrainer) -> None:
        self._batch_idx = -1
        self.training_epoch_started.emit(trainer.epoch)

    def _cb_train_epoch_end(self, trainer: BaseTrainer) -> None:
        if self._stop_requested:
            trainer.stop = True
        self._current_epoch = trainer.epoch
        # 首个 epoch 结束后补齐 loss 分量名（on_train_start 时尚不可用）
        if not self._train_loss_names and trainer.loss_names:
            self._train_loss_names = tuple(trainer.loss_names)
        # 必须用 tloss（整 epoch 滑动均值），不能用 loss_items（最后一个 batch）。
        # 末 batch 无前景时 box/seg/dfl(l1) 会为 0，曲线就会掉到 0，
        # 而 ultralytics results.csv 写的是 tloss。
        tloss = trainer.tloss if trainer.tloss is not None else trainer.loss_items
        loss_dict = trainer.label_loss_items(tloss) if tloss is not None else None
        if loss_dict and isinstance(loss_dict, dict):
            self._metrics_model.update_loss(trainer.epoch, loss_dict)
            self.training_loss_updated.emit({"epoch": trainer.epoch, "loss": loss_dict})
        self.training_epoch_finished.emit(trainer.epoch)

    def _cb_train_batch_start(self, trainer: BaseTrainer) -> None:
        self._batch_idx += 1
        self.training_batch_started.emit(trainer.epoch, self._batch_idx)

    def _cb_train_batch_end(self, trainer: BaseTrainer) -> None:
        loss_dict = trainer.label_loss_items(trainer.loss_items)
        losses: dict[str, float] = loss_dict if isinstance(loss_dict, dict) else {}
        self.training_batch_finished.emit(trainer.epoch, self._batch_idx, losses)

    def _cb_train_end(self, trainer: BaseTrainer) -> None:
        self._strip_rate_checkpoint(trainer)
        self._trainer = None
        if self._stop_requested:
            return
        self.training_finished.emit()

    # ── fit 回调（train + val 循环级别） ──────────────

    def _cb_fit_epoch_end(self, trainer: BaseTrainer) -> None:
        """fit epoch 结束 → 用 trainer.metrics 更新训练中验证的指标与摘要。

        ``trainer.metrics`` 是 ``trainer.validate()`` 的返回值，
        即 validator.metrics.results_dict（含 mAP / precision / recall 等键），
        作为训练中验证的权威数据源，在此统一更新曲线、混淆矩阵、
        持久化摘要（val_metrics.json）并发射 val_finished。

        - ``trainer.metrics`` 为空 → 本 epoch 未执行验证（val=False 或 DDP 非主进程）
        - ``validator.training`` 为 False → final_eval 的独立验证，无 epoch 概念
        """
        metrics_dict = trainer.metrics
        if not metrics_dict:
            return
        validator = getattr(trainer, "validator", None)
        if validator is None or not getattr(validator, "training", False):
            return
        overkill_rate, miss_rate, merged_metrics = self._compute_val_rates(validator)
        confusion = self._extract_confusion(validator)

        split = validator.args.split
        data = self._metrics_model.build_val_metrics_dict(
            epoch=trainer.epoch,
            split=split,
            metrics_dict=metrics_dict,
            confusion=confusion,
            overkill_rate=overkill_rate,
            miss_rate=miss_rate,
        )

        self._metrics_model.update_metrics(metrics_dict, overkill_rate, miss_rate)
        self._metrics_model.save_val_metrics(trainer.epoch, data)
        self._save_rate_checkpoint(
            trainer, overkill_rate, miss_rate, merged_metrics is not None,
        )

        if merged_metrics:
            self.image_metrics_updated.emit(merged_metrics)

        self.val_finished.emit(data)

    # ── 验证回调 ──────────────────────────────────

    def _cb_val_start(self, validator: BaseValidator) -> None:
        self.val_started.emit(len(validator.dataloader))

    def _cb_val_batch_start(self, validator: BaseValidator) -> None:
        """验证 batch 开始 → 仅独立验证时检查中断请求。

        不能用 ``validator.training`` 区分：训练结束的 ``final_eval``
        以 ``validator(model=best.pt)`` 调用，会把 ``training`` 置为
        False，若此时仍按独立验证抛错，会把「训练中断」误报成
        「验证已被用户中断」。

        训练内验证（含 epoch val / final_eval）一律不在此打断，
        由 ``trainer.stop`` 在 epoch 边界生效；仅 ``_active_op=="val"``
        的独立 ``model.val()`` 抛出 ``InterruptedError``。
        """
        if self._stop_requested and getattr(self, "_active_op", None) == "val":
            raise InterruptedError("验证已被用户中断")
        self.val_batch_started.emit(validator.batch_i)

    def _cb_val_batch_end(self, validator: BaseValidator) -> None:
        self.val_batch_finished.emit(validator.batch_i, {})

    def _cb_val_end(self, validator: BaseValidator) -> None:
        """验证结束 → 训练中仅更新 val_loss，独立验证构建完整摘要并发射。

        训练中的验证指标（曲线/摘要/val_finished）统一由
        ``_cb_fit_epoch_end`` 处理 —— trainer.metrics 才是训练验证的权威数据源。
        """
        if getattr(validator, "training", False):
            self._update_val_loss(validator)
            return

        metrics_dict = self._metrics_obj_to_dict(getattr(validator, "metrics", None))
        overkill_rate, miss_rate, merged_metrics = self._compute_val_rates(validator)
        confusion = self._extract_confusion(validator)

        split = validator.args.split
        data = self._metrics_model.build_val_metrics_dict(
            epoch=-1,
            split=split,
            metrics_dict=metrics_dict,
            confusion=confusion,
            overkill_rate=overkill_rate,
            miss_rate=miss_rate,
        )

        self._metrics_model.save_val_metrics(split, data)

        if merged_metrics:
            self.image_metrics_updated.emit(merged_metrics)

        self.val_finished.emit(data)

    def _update_val_loss(self, validator: BaseValidator) -> None:
        """训练中验证结束 → 提取验证损失，持久化（val_loss.csv）并发独立曲线信号。

        仅在 ``validator.training=True`` 时调用。
        当前 ultralytics 的 ``validator.loss`` 为 ``{name: tensor}`` 字典
        （各分量已按 batch 累加，尚未取平均）；兼容旧版一维/标量张量。

        Args:
            validator: ultralytics BaseValidator 实例。
        """
        val_loss = getattr(validator, "loss", None)
        dataloader = getattr(validator, "dataloader", None)
        if val_loss is None or dataloader is None:
            return

        n_batches = max(len(dataloader), 1)
        val_loss_dict: dict[str, float] = {}

        if isinstance(val_loss, dict):
            # 现行 API：{ce_loss: Σ, dice_loss: Σ, ...}，按 batch 数取平均
            if not self._train_loss_names:
                self._train_loss_names = tuple(val_loss.keys())
            for name, value in val_loss.items():
                val_loss_dict[f"val/{name}"] = round(
                    float(value.detach().cpu()) / n_batches, 5,
                )
        elif self._train_loss_names:
            # 旧版 API：累加后的标量/向量张量，按 _train_loss_names 对齐
            loss_tensor = val_loss.detach().cpu().flatten()
            if loss_tensor.numel() == len(self._train_loss_names):
                loss_tensor = loss_tensor / n_batches
                val_loss_dict = {
                    f"val/{name}": round(float(v), 5)
                    for name, v in zip(self._train_loss_names, loss_tensor)
                }

        if not val_loss_dict:
            return
        self._metrics_model.update_val_loss(self._current_epoch, val_loss_dict)
        self.validation_loss_updated.emit({
            "epoch": self._current_epoch,
            "loss": val_loss_dict,
        })

    def _extract_confusion(self, validator: BaseValidator) -> dict | None:
        """从 validator 提取混淆矩阵，更新内存并返回摘要条目。

        Args:
            validator: ultralytics BaseValidator 实例。

        Returns:
            {"names": [...], "matrix": [[...]]} 或 None（无混淆矩阵时）。
        """
        conf_matrix = getattr(validator, "confusion_matrix", None)
        if conf_matrix is None:
            return None
        matrix = conf_matrix.matrix
        if hasattr(matrix, "tolist"):
            matrix = matrix.tolist()
        names_dict = getattr(conf_matrix, "names", None) or {}
        names = list(names_dict.values())
        task = getattr(conf_matrix, "task", "detect")
        if task not in {"classify", "semantic"}:
            names = [*names, "background"]
        self._metrics_model.update_confusion(names, matrix)
        return {"names": names, "matrix": matrix}

    def _get_task_metric_attrs(self, task: str) -> tuple[str, ...]:
        """返回指定任务类型对应的 Metric 子对象属性名。

        子类可重写此方法来扩展或覆盖映射（例如新增自定义任务类型）。

        ==========  ====================  ==========================================
        任务         Metrics 类             image_metrics 来源
        ==========  ====================  ==========================================
        detect      DetMetrics            box.image_metrics
        obb         OBBMetrics            box.image_metrics
        segment     SegmentMetrics        box + seg.image_metrics 合并
        pose        PoseMetrics           box + pose.image_metrics 合并
        classify    ClassifyMetrics       无 → 改走混淆矩阵聚合
        semantic    SemanticMetrics       无 → 改走混淆矩阵聚合
        ==========  ====================  ==========================================

        Args:
            task: 任务类型字符串（detect / obb / segment / pose / classify / semantic）。

        Returns:
            Metric 子对象属性名 tuple，如 ``("box", "seg")``。空 tuple 表示改用混淆矩阵。
        """
        return {
            "detect": ("box",),
            "obb": ("box",),
            "segment": ("box", "seg"),
            "yoloe": ("box", "seg"),
            "pose": ("box", "pose"),
        }.get(task, ())

    @staticmethod
    def _rates_from_confusion(conf_matrix: Any) -> tuple[float, float]:
        """从混淆矩阵按类宏平均计算过杀率 / 漏检率。

        矩阵布局为 ``[pred, true]``（classify / semantic 导出格式）。
        - 过杀率 = 1 - macro precision（各类 FP/(TP+FP) 均值）
        - 漏检率 = 1 - macro recall（各类 FN/(TP+FN) 均值）
        无样本的类别不参与平均。

        Args:
            conf_matrix: ultralytics ``ConfusionMatrix`` 实例。

        Returns:
            (overkill_rate, miss_rate)。矩阵为空时返回 (0.0, 0.0)。
        """
        import numpy as np

        matrix = getattr(conf_matrix, "matrix", None)
        if matrix is None:
            return 0.0, 0.0
        if hasattr(matrix, "detach"):
            matrix = matrix.detach().cpu().numpy()
        arr = np.asarray(matrix, dtype=float)
        if arr.size == 0:
            return 0.0, 0.0

        task = getattr(conf_matrix, "task", "detect")
        # detect/obb 末行末列为 background，计算时剔除
        if task not in {"classify", "semantic"} and arr.shape[0] > 1:
            arr = arr[:-1, :-1]

        tp = np.diag(arr)
        fp = arr.sum(axis=1) - tp
        fn = arr.sum(axis=0) - tp
        with np.errstate(divide="ignore", invalid="ignore"):
            precision = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
            recall = np.where(tp + fn > 0, tp / (tp + fn), np.nan)
        overkill = (
            float(1.0 - np.nanmean(precision))
            if np.any(~np.isnan(precision))
            else 0.0
        )
        miss = (
            float(1.0 - np.nanmean(recall))
            if np.any(~np.isnan(recall))
            else 0.0
        )
        return overkill, miss

    def _compute_val_rates(
        self, validator: BaseValidator,
    ) -> tuple[float, float, dict | None]:
        """从 validator 实时计算过杀率/漏检率。

        - detect / obb / segment / pose：按逐图 TP/FP/FN（image_metrics）
          统计「含 FP / 含 FN 的图像占比」。
        - classify / semantic：无逐图指标，从混淆矩阵微平均 FP/FN 率。
          不返回 merged_metrics（不写库）。

        仅在主进程（RANK ∈ {-1, 0}）执行，避免 DDP 重复。

        Args:
            validator: ultralytics BaseValidator 实例。

        Returns:
            (overkill_rate, miss_rate, merged_metrics):
            - overkill_rate / miss_rate: 0~1
            - merged_metrics: {filename: {tp, fp, fn}} 或 None
        """
        from openly.modules.training.models.yolo.ultralytics.utils import RANK
        if RANK not in {-1, 0}:
            return 0.0, 0.0, None

        task = getattr(
            getattr(validator, "confusion_matrix", None), "task", None,
        ) or getattr(validator, "args", type("_Args", (), {"task": "detect"})()).task
        attr_names = self._get_task_metric_attrs(task)

        # ── classify / semantic：混淆矩阵聚合，不输出逐图 TP/FP/FN ──
        if not attr_names:
            conf_matrix = getattr(validator, "confusion_matrix", None)
            if conf_matrix is None:
                return 0.0, 0.0, None
            overkill, miss = self._rates_from_confusion(conf_matrix)
            return overkill, miss, None

        metrics_obj = getattr(validator, "metrics", None)
        if metrics_obj is None:
            return 0.0, 0.0, None

        merged: dict[str, dict[str, int]] = {}
        for attr in attr_names:
            metric = getattr(metrics_obj, attr, None)
            if metric is None:
                continue
            im_metrics: dict = getattr(metric, "image_metrics", None) or {}
            for im_name, m in im_metrics.items():
                if im_name not in merged:
                    merged[im_name] = {"tp": 0, "fp": 0, "fn": 0}
                merged[im_name]["tp"] += m.get("tp", 0)
                merged[im_name]["fp"] += m.get("fp", 0)
                merged[im_name]["fn"] += m.get("fn", 0)

        if not merged:
            return 0.0, 0.0, None

        total = len(merged)
        fp_count = sum(1 for m in merged.values() if m.get("fp", 0) > 0)
        fn_count = sum(1 for m in merged.values() if m.get("fn", 0) > 0)
        overkill_rate = fp_count / total if total > 0 else 0.0
        miss_rate = fn_count / total if total > 0 else 0.0
        return overkill_rate, miss_rate, merged

    def _reset_rate_checkpoint(self, trainer: BaseTrainer) -> None:
        """新训练清空过杀漏检最优分；续训则读回已保存的分数。

        Args:
            trainer: ultralytics BaseTrainer 实例。
        """
        self._best_rate_score = None
        if not getattr(trainer.args, "resume", False):
            return
        meta_path = self._rate_checkpoint_paths(trainer)[1]
        if not meta_path.is_file():
            return
        try:
            meta = read_yaml(meta_path)
        except Exception:
            LOGGER.exception(f"读取过杀漏检最优记录失败 path={meta_path}")
            return
        score = meta.get("score")
        if isinstance(score, (int, float)):
            self._best_rate_score = float(score)
            LOGGER.info(
                f"续训沿用过杀漏检最优分 score={self._best_rate_score:.4f} "
                f"epoch={meta.get('epoch')}"
            )

    def _rate_checkpoint_paths(self, trainer: BaseTrainer) -> tuple[Path, Path]:
        """返回过杀漏检权重及其分数记录的路径。

        Args:
            trainer: ultralytics BaseTrainer 实例。

        Returns:
            (best_rate.pt, best_rate.yaml)。
        """
        wdir = Path(trainer.wdir)
        pt_path = wdir / self._RATE_CHECKPOINT_NAME
        return pt_path, pt_path.with_suffix(".yaml")

    def _save_rate_checkpoint(
        self,
        trainer: BaseTrainer,
        overkill_rate: float,
        miss_rate: float,
        has_image_metrics: bool,
    ) -> None:
        """过杀率 + 漏检率创新低时，把本轮 ``last.pt`` 复制为 ``best_rate.pt``。

        ``on_fit_epoch_end`` 发生在 ``save_model()`` 之后，``last.pt`` 就是本轮
        EMA 权重。``best.pt`` 仍只由 mAP fitness 决定，两者互不覆盖。

        检测类任务没有逐图 TP/FP/FN 时不算有效验证，避免把 0 当成满分写盘。
        分类 / 语义分割没有逐图指标，以混淆矩阵算出的比率为准。

        Args:
            trainer: ultralytics BaseTrainer 实例。
            overkill_rate: 本轮过杀率，0~1。
            miss_rate: 本轮漏检率，0~1。
            has_image_metrics: 是否拿到逐图 TP/FP/FN。
        """
        from openly.modules.training.models.yolo.ultralytics.utils import RANK

        if RANK not in {-1, 0}:
            return
        if not has_image_metrics:
            validator = getattr(trainer, "validator", None)
            task_name = getattr(getattr(validator, "args", None), "task", "detect")
            # 检测类没有逐图统计就不是有效验证；分类/语义则必须有混淆矩阵
            if self._get_task_metric_attrs(task_name):
                return
            if getattr(validator, "confusion_matrix", None) is None:
                return

        score = self._hook_rate_checkpoint_score(overkill_rate, miss_rate)
        best = getattr(self, "_best_rate_score", None)
        if best is not None and score >= best:
            return

        last = Path(getattr(trainer, "last", ""))
        if not last.is_file():
            LOGGER.warning(
                f"过杀漏检最优权重未保存，last.pt 不存在 epoch={trainer.epoch}"
            )
            return

        pt_path, meta_path = self._rate_checkpoint_paths(trainer)
        # 日志用 1-based，与进度条 ``63/100`` 对齐
        epoch = int(trainer.epoch) + 1
        try:
            pt_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(last, pt_path)
            write_yaml(meta_path, {
                "epoch": epoch,
                "overkill_rate": overkill_rate,
                "miss_rate": miss_rate,
                "score": score,
            })
        except Exception:
            LOGGER.exception(
                f"保存过杀漏检最优权重失败 path={pt_path} epoch={epoch}"
            )
            return

        self._best_rate_score = score
        LOGGER.info(
            f"保存过杀漏检最优权重 path={pt_path.name} epoch={epoch} "
            f"overkill={overkill_rate:.4f} miss={miss_rate:.4f} score={score:.4f}"
        )

    def _strip_rate_checkpoint(self, trainer: BaseTrainer) -> None:
        """训练结束时去掉 ``best_rate.pt`` 的优化器，与 ``best.pt`` 对齐。

        Args:
            trainer: ultralytics BaseTrainer 实例。
        """
        from openly.modules.training.models.yolo.ultralytics.utils import RANK
        from openly.modules.training.models.yolo.ultralytics.utils.torch_utils import (
            strip_optimizer,
        )

        if RANK not in {-1, 0}:
            return
        pt_path = self._rate_checkpoint_paths(trainer)[0]
        if not pt_path.is_file():
            return
        try:
            strip_optimizer(pt_path)
        except Exception:
            LOGGER.exception(f"去除过杀漏检权重优化器失败 path={pt_path}")

    def _cb_predict_start(self, predictor: BasePredictor) -> None:
        """预测引擎启动 → 记录日志。"""
        LOGGER.info("ultralytics 预测引擎启动")

    def _cb_predict_batch_start(self, predictor: BasePredictor) -> None:
        """预测 batch 开始 → 检查中断请求。

        与独立验证相同：抛出 ``InterruptedError`` 跳出 ultralytics
        ``stream_inference`` 循环（不改 vendor）。
        """
        if self._stop_requested:
            raise InterruptedError("预测已被用户中断")

    def _cb_predict_end(self, predictor: BasePredictor) -> None:
        """预测引擎结束 → 记录日志。"""
        LOGGER.info("ultralytics 预测引擎结束")

    def _cb_export_start(self, exporter: Exporter) -> None:
        """导出开始：发射信号，并把切片参数写入产物 metadata（ONNX metadata_props）。

        切片参数**不**传给 ``Exporter`` 构造（会被 ``_drop_unsupported_export_args`` 剔除），
        只通过本回调写入 ``exporter.metadata``，最终进 ONNX ``metadata_props``。
        值来自 ``self.params``（export 分组 UI / 参数文件），与 train 共用同一套 slice* 键。
        """
        self.export_started.emit()
        if not self._hook_supports_sahi():
            return
        do_slice = bool(self.params.get("slice", False))
        exporter.metadata["slice"] = do_slice
        if do_slice:
            exporter.metadata["slice_w"] = int(self.params.get("slice_w", 256))
            exporter.metadata["slice_h"] = int(self.params.get("slice_h", 256))
            exporter.metadata["slice_overlap_w_r"] = float(
                min(max(float(self.params.get("slice_overlap_w_r", 0.25) or 0.25), 0.0), 0.99)
            )
            exporter.metadata["slice_overlap_h_r"] = float(
                min(max(float(self.params.get("slice_overlap_h_r", 0.25) or 0.25), 0.0), 0.99)
            )
            exporter.metadata["slice_conf"] = float(self.params.get("slice_conf", 0.01) or 0.01)
            exporter.metadata["slice_match_metric"] = str(
                self.params.get("slice_match_metric", "IOS") or "IOS"
            ).upper()
            exporter.metadata["slice_match_threshold"] = float(
                self.params.get("slice_match_threshold", 0.5) or 0.5
            )
            LOGGER.info(
                f"导出写入切片 metadata slice_w={exporter.metadata['slice_w']} "
                f"slice_h={exporter.metadata['slice_h']} "
                f"overlap=({exporter.metadata['slice_overlap_w_r']},"
                f"{exporter.metadata['slice_overlap_h_r']})"
            )

    def _cb_export_end(self, exporter: Exporter) -> None:
        """导出引擎结束 → 记录日志。

        产物路径由 ``YoloModel.export`` 在拿到 ``model.export()`` 返回值后发射，
        此处只记录日志：``exporter.file`` 是导出前的基准路径（即输入的权重路径），
        不能代表最终产物。
        """
        LOGGER.info(f"ultralytics 导出引擎结束 file={exporter.file}")
