import glob
import shutil
import yaml
from pathlib import Path
from APP.Ops.run import RunMes
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP import EXPERIMENT_SETTINGS, PROJ_SETTINGS, ExperimentSetting
from APP.Data.datasets import Dataset
from APP.Utils import getExperimentPath, guess_dataset_task
from ultralytics.utils import yaml_load, yaml_save, LOGGER
from ultralytics.utils.files import increment_path

class ExperimentsModel(QAbstractListModel):
    def __init__(self,experiments_tool, experiments=None ):
        super().__init__()
        self.experiments = experiments or []
        self.descriptions = {}  # 存储每个实验的描述
        self.tasks = {}  # 存储每个实验的任务类型
        self.experiments_tool = experiments_tool

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.experiments):
            return None

        experiment_name = self.experiments[index.row()]
        
        if role == Qt.DisplayRole:
            return experiment_name
        elif role == Qt.UserRole:
            return self.descriptions.get(experiment_name, "暂无描述")
        elif role == Qt.ToolTipRole:
            return f"实验名称: {experiment_name}\n描述: {self.descriptions.get(experiment_name, '暂无描述')}"

    def setData(self, index, value, role=Qt.EditRole):
        """设置模型数据"""
        if not index.isValid() or role != Qt.EditRole:
            return False
            
        row = index.row()
        if row >= len(self.experiments):
            return False
            
        old_name = self.experiments[row]
        new_name = value
        
        # 检查名称是否有效
        if not new_name or new_name == old_name:
            return False
            
        # 检查新名称是否已存在
        if new_name in self.experiments:
            return False
            
        # 重命名实验目录
        project = getattr(self, 'project', None)
        if project:
            old_path = Path(project) / "experiments" / old_name
            new_path = Path(project) / "experiments" / new_name
            
            if old_path.exists():
                try:
                    if not self.experiments_tool.dataset.image_data_db.update_experiment_column(old_name, new_name):
                        return False
                    old_path.rename(new_path)
                    # 更新模型
                    self.experiments[row] = new_name
                    # 更新描述字典中的键
                    if old_name in self.descriptions:
                        self.descriptions[new_name] = self.descriptions[old_name]
                        del self.descriptions[old_name]
                    # 更新tasks字典中的键
                    if old_name in self.tasks:
                        self.tasks[new_name] = self.tasks[old_name]
                        del self.tasks[old_name]
                    # 更新配置文件中的名称
                    experiment_settings = ExperimentSetting()
                    experiment_settings.load(new_name)
                    # 更新项目实验目录
                    PROJ_SETTINGS.renameExperiment(old_name, new_name)
                    self.dataChanged.emit(index, index)
                    return True
                except Exception as e:
                    print(f"重命名实验失败: {str(e)}")
                    return False
        else:
            # 如果没有项目路径，只更新模型中的名称
            self.experiments[row] = new_name
            if old_name in self.descriptions:
                self.descriptions[new_name] = self.descriptions[old_name]
                del self.descriptions[old_name]
            if old_name in self.tasks:
                self.tasks[new_name] = self.tasks[old_name]
                del self.tasks[old_name]
            self.dataChanged.emit(index, index)
            return True
            
        return False

    def rowCount(self, parent=QModelIndex()):
        return len(self.experiments)

    def add_experiment(self, name, description="暂无描述", task=""):
        self.beginInsertRows(QModelIndex(), self.rowCount(), self.rowCount())
        self.experiments.append(name)
        self.descriptions[name] = description
        if task:
            self.tasks[name] = task
        self.endInsertRows()

    def remove_experiment(self, index):
        """删除实验"""
        if 0 <= index < len(self.experiments):
            experiment_name = self.experiments[index]
            
            # 从模型中移除
            self.beginRemoveRows(QModelIndex(), index, index)
            self.experiments.pop(index)
            if experiment_name in self.descriptions:
                del self.descriptions[experiment_name]
            if experiment_name in self.tasks:
                del self.tasks[experiment_name]
            self.endRemoveRows()
            return True
        return False

    def update_experiment(self, index, name=None, description=None, task=None):
        if 0 <= index < len(self.experiments):
            if name is not None:
                old_name = self.experiments[index]
                self.experiments[index] = name
                # 更新描述字典中的键
                if old_name in self.descriptions:
                    self.descriptions[name] = self.descriptions[old_name]
                    del self.descriptions[old_name]
                # 更新tasks字典中的键
                if old_name in self.tasks:
                    self.tasks[name] = self.tasks[old_name]
                    del self.tasks[old_name]
            if description is not None:
                experiment_name = self.experiments[index]
                self.descriptions[experiment_name] = description
            if task is not None:
                experiment_name = self.experiments[index]
                self.tasks[experiment_name] = task
            self.dataChanged.emit(self.index(index), self.index(index))

    def rename_experiment(self, old_name, new_name):
        """重命名实验"""
        if old_name in self.experiments and new_name not in self.experiments:
            index = self.experiments.index(old_name)
            self.experiments[index] = new_name
            # 更新描述字典中的键
            if old_name in self.descriptions:
                self.descriptions[new_name] = self.descriptions[old_name]
                del self.descriptions[old_name]
            # 更新tasks字典中的键
            if old_name in self.tasks:
                self.tasks[new_name] = self.tasks[old_name]
                del self.tasks[old_name]
            self.dataChanged.emit(self.index(index), self.index(index))
            return True
        return False

    def set_experiment_description(self, experiment_name, description):
        """设置实验描述"""
        if experiment_name in self.experiments:
            self.descriptions[experiment_name] = description
            index = self.experiments.index(experiment_name)
            self.dataChanged.emit(self.index(index), self.index(index))
            return True
        return False

    def set_experiment_task(self, experiment_name, task):
        """设置实验任务类型"""
        if experiment_name in self.experiments:
            self.tasks[experiment_name] = task
            index = self.experiments.index(experiment_name)
            self.dataChanged.emit(self.index(index), self.index(index))
            return True
        return False

    def get_experiment_task(self, experiment_name):
        """获取实验任务类型"""
        return self.tasks.get(experiment_name, "")

    def flags(self, index):
        """返回项目标志"""
        if not index.isValid():
            return Qt.NoItemFlags
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable


class ExperimentsDelegate(QStyledItemDelegate):
    def __init__(self, parent=None):
        super().__init__(parent)
        
    def paint(self, painter, option, index):
        # 获取实验名称和描述
        experiment_name = index.data(Qt.DisplayRole)
        
        # 使用 QStyle 绘制背景，以支持主题
        style = option.widget.style() if option.widget else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, option, painter, option.widget)
        
        # 绘制边框，使用系统调色板中的高亮颜色
        palette = option.palette
        if option.state & QStyle.State_Selected:
            border_color = palette.color(QPalette.ColorRole.Text)
        elif option.state & QStyle.State_MouseOver:
            border_color = palette.color(QPalette.ColorRole.Text)
        else:
            border_color = palette.color(QPalette.ColorRole.Text)
        
        painter.setPen(QPen(border_color, 2))
        painter.drawRect(option.rect.adjusted(1, 1, -1, -1))
        
        # 绘制实验名称
        name_rect = QRect(option.rect.left() + 10, option.rect.top() + 5, 
                         option.rect.width() - 20, option.rect.height() - 10)
        
        # 根据选中状态设置文本颜色
        text_color = palette.color(QPalette.ColorRole.Text)
            
        painter.setPen(text_color)
        font = painter.font()
        font.setBold(True)
        font.setPointSize(10)
        painter.setFont(font)
        painter.drawText(name_rect, Qt.AlignLeft | Qt.AlignVCenter, experiment_name)
        
        # 获取实验的任务类型并显示
        task_type = self.getExperimentTask(experiment_name, index)
        if task_type:
            # 设置任务类型文本的字体
            task_font = painter.font()
            task_font.setBold(False)
            task_font.setPointSize(8)
            painter.setFont(task_font)
            
            # 计算任务类型文本的位置（右对齐）
            task_text_rect = QRect(option.rect.left() + 10, option.rect.top() + 5,
                                  option.rect.width() - 20, option.rect.height() - 10)
            painter.drawText(task_text_rect, Qt.AlignRight | Qt.AlignVCenter, task_type)
    
    def getExperimentTask(self, experiment_name, index):
        """获取实验的任务类型"""
        # 从模型中获取任务类型数据
        model = index.model()
        if hasattr(model, 'get_experiment_task'):
            return model.get_experiment_task(experiment_name)
        return ''
    
    def sizeHint(self, option, index):
        return QSize(200, 35)
        
    def createEditor(self, parent, option, index):
        """创建编辑器"""
        # 创建行编辑器用于重命名实验
        line_edit = QLineEdit(parent)
        line_edit.setStyleSheet("""
                    QLineEdit {
                                border: none;}""")
        return line_edit
        
    def setEditorData(self, editor, index):
        """设置编辑器数据"""
        value = index.model().data(index, Qt.ItemDataRole.DisplayRole)
        editor.setText(value)
        editor.selectAll()
        
    def setModelData(self, editor, model, index):
        """保存编辑器数据到模型"""
        value = editor.text()
        model.setData(index, value)
        
    def updateEditorGeometry(self, editor, option, index):
        """更新编辑器几何位置"""
        # 计算名称区域的位置，为任务类型留出空间
        # 任务类型在右侧，所以编辑框不应占据整个宽度
        name_rect = QRect(option.rect.left() + 10, option.rect.top() + 5, 
                         option.rect.width() - 80, option.rect.height() - 10)
        editor.setGeometry(name_rect)


class ExperimentsTool(QObject):
    Change_Task_Signal = Signal(str)
    def __init__(self,
                 parent,
                 experiments_show_lv: QListView,
                 experiments_desc_l: QLabel,
                 panel_experiments_add_pb: QPushButton,
                 panel_experiments_sub_pb: QPushButton,
                 dataset: Dataset,
                 run: RunMes):
        super().__init__(parent)
        self.project = ""
        self.experiments_show_lv = experiments_show_lv
        self.experiments_desc_l = experiments_desc_l
        self.panel_experiments_add_pb = panel_experiments_add_pb
        self.panel_experiments_sub_pb = panel_experiments_sub_pb
        self.dataset = dataset
        self.run = run
        self.model = ExperimentsModel(experiments_tool=self)
        self.current_selected_index = None
        self.desc_editing = False  # 标记描述是否正在编辑
        self.setUi()
        self.eventConnect()
    
    def setUi(self):
        # 设置模型和委托
        self.experiments_show_lv.setModel(self.model)
        self.delegate = ExperimentsDelegate()
        self.experiments_show_lv.setItemDelegate(self.delegate)
        
        # 设置列表视图的编辑触发方式为双击
        self.experiments_show_lv.setEditTriggers(QAbstractItemView.DoubleClicked)
        
        self.experiments_show_lv.setSpacing(5)
        
        # 设置描述标签的属性
        self.experiments_desc_l.setWordWrap(True)
        self.experiments_desc_l.setCursor(Qt.PointingHandCursor)
        self.experiments_desc_l.setToolTip("双击编辑描述")
        self.experiments_desc_l.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.experiments_show_lv.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.experiments_show_lv.customContextMenuRequested.connect(self.show_context_menu)

    def eventConnect(self):
        # 连接添加实验按钮的点击事件
        self.panel_experiments_add_pb.clicked.connect(self.addNewExperiment)
        # 连接删除实验按钮的点击事件
        self.panel_experiments_sub_pb.clicked.connect(self.removeExperiment)
        # 连接列表项选择事件
        self.experiments_show_lv.clicked.connect(self.on_experiment_selected)
        # 连接模型的dataChanged信号，用于处理重命名后的错误提示
        self.model.dataChanged.connect(self.onModelDataChanged)
        # 连接描述标签双击事件
        self.experiments_desc_l.mouseDoubleClickEvent = self.editDescriptionFromLabel

    def onModelDataChanged(self, topLeft, bottomRight):
        """处理模型数据变化"""
        # 这里可以处理重命名失败的情况，例如显示错误消息
        pass

    def initProject(self, project):
        self.project = project
        # 将项目路径设置到模型中，以便重命名时使用
        self.model.project = project
        experiments_path = Path(project) / "experiments"
        if experiments_path.exists():
            experiments = PROJ_SETTINGS.experiments
            self.model.experiments = experiments
            
            # 加载每个实验的描述和任务类型
            for exp in experiments:
                description, task = self.getExperimentDescriptionAndTask(exp)
                self.model.descriptions[exp] = description if description else "暂无描述"
                self.model.tasks[exp] = task if task else PROJ_SETTINGS["init_task"]
            self.model.layoutChanged.emit()
        else:
            self.model.experiments = []
            self.model.descriptions = {}
            self.model.tasks = {}

    def openExperiment(self, experiment):
        experiment_path = Path(getExperimentPath(experiment))
        #检查实验是否存在,不存在则创建新实验
        if not experiment_path.exists():
            self.addNewExperiment(False, experiment)

        models = guess_dataset_task(PROJ_SETTINGS.dataset)
        if EXPERIMENT_SETTINGS["task"] not in models:
            QMessageBox.information(self.parent(), "提示", f"实验任务{EXPERIMENT_SETTINGS["task"]}与数据集{PROJ_SETTINGS.dataset}不兼容，已自动更改实验任务为{models[0]}")
            EXPERIMENT_SETTINGS.update({"task": models[0]})
        
        EXPERIMENT_SETTINGS.load(experiment)
        # 更新模型中的任务类型
        self.model.set_experiment_task(experiment, EXPERIMENT_SETTINGS["task"])
        if self.dataset.task != EXPERIMENT_SETTINGS["task"]:
            self.Change_Task_Signal.emit(EXPERIMENT_SETTINGS["task"])
        self.run.plot_metrics.init_metrics()

    def on_experiment_selected(self, index):
        """当实验项被选中时，显示其描述"""
        # 检查是否正在训练中，如果正在训练则禁止切换实验
        if LOGGER.training:
            QMessageBox.warning(self.parent(), "警告", "训练正在进行中，无法切换实验！")
            # 重新选择当前实验
            if self.current_selected_index is not None:
                self.experiments_show_lv.setCurrentIndex(self.current_selected_index)
            return
            
        self.current_selected_index = index
        experiment_name = self.model.experiments[index.row()]
        if not self.desc_editing:  # 只有在描述未编辑时才更新显示
            description = self.model.descriptions.get(experiment_name, "暂无描述")
            self.experiments_desc_l.setText(description)
        self.openExperiment(experiment_name)
        

    def getExperimentDescriptionAndTask(self, experiment_name):
        """从SETTINGS.yaml文件中获取实验描述"""
        try:
            config_path = Path(self.project) / "experiments" / experiment_name / "SETTINGS.yaml"
            if config_path.exists():
                config = yaml_load(config_path)
                return config.get('description', '暂无描述'), config.get('task', '')
            else:
                return None, ""
        except Exception as e:
            print(f"读取实验配置文件失败: {e}")
            return "描述加载失败", ""


    def addNewExperiment(self, b=False, experiment_name=""):
        """添加一个新的实验项"""
        if experiment_name != "":
            new_experiment_name = experiment_name
            new_experiment_path = Path(self.project) / "experiments" / new_experiment_name
            if new_experiment_path.exists():
                QMessageBox.information(self.parent(), "提示", f"实验:{new_experiment_name}已存在，无法创建该实验")
                return ""
        else:
            experiment_path = Path(self.project) / "experiments" / "experiment"
            new_experiment_path = increment_path(experiment_path, sep="_")
            new_experiment_name = Path(new_experiment_path).name

        if not self.dataset.image_data_db.add_experiment_column(new_experiment_name):
            return ""
        
        #创建目录
        Path(new_experiment_path).mkdir(parents=True, exist_ok=True)

        # 创建默认的SETTINGS.yaml文件
        experiment_settings = ExperimentSetting()
        experiment_settings.load(new_experiment_name)
        experiment_settings.setDescription("新建实验")
        task = self.dataset.task if self.dataset.task else PROJ_SETTINGS["init_task"]
        experiment_settings.update({"task": task})

        # 添加到项目实验目录
        PROJ_SETTINGS.addExperiment(new_experiment_name)
        
        # 添加到模型
        self.model.add_experiment(new_experiment_name, "新建实验", task)
        
        # 选中新建的实验并触发重命名
        self.selectExperimentByName(new_experiment_name)
        QTimer.singleShot(100, lambda: self.startRenameExperiment())

        return new_experiment_name
    
    def copyExperiment(self, experimented):
        """复制experimented实验"""
        experiment_path = Path(self.project) / "experiments" / f"copy_{experimented}"
        copy_experiment_path = increment_path(experiment_path, sep="_")
        copy_experiment_name = Path(copy_experiment_path).name
        experimented_path = getExperimentPath(experimented)

        #数据库复制实验
        if not self.dataset.image_data_db.copy_experiment_column(experimented, copy_experiment_name):
            return ""
        
        #复制实验目录
        shutil.copytree(experimented_path, copy_experiment_path, dirs_exist_ok=True)

        #修改实验名和实验描述
        experiment_settings = ExperimentSetting()
        experiment_settings.load(copy_experiment_name)
        experiment_settings.setDescription(f"{experimented}的复制实验")

        #添加到项目实验目录
        PROJ_SETTINGS.addExperiment(copy_experiment_name)
        
        # 添加到模型
        self.model.add_experiment(copy_experiment_name,description=experiment_settings["description"], task=experiment_settings["task"])
        
        # 选中复制的实验并触发重命名
        self.selectExperimentByName(copy_experiment_name)
        QTimer.singleShot(100, lambda: self.startRenameExperiment())

    def removeExperiment(self):
        """删除选中的实验"""
        # 检查是否有选中的实验
        if self.current_selected_index is None or not self.current_selected_index.isValid():
            QMessageBox.information(self.parent(), "提示", "请先选择要删除的实验")
            return
            
        experiment_name = self.model.experiments[self.current_selected_index.row()]
        deleted_index_row = self.current_selected_index.row()
        
        # 确认删除
        reply = QMessageBox.question(
            self.parent(), 
            "确认删除", 
            f"确定要删除实验 '{experiment_name}' 吗？\n此操作不可恢复！",
            QMessageBox.Yes | QMessageBox.No, 
            QMessageBox.No
        )

        if reply == QMessageBox.Yes:
            # 删除数据库列
            if not self.dataset.image_data_db.remove_experiment_column(experiment_name):
                return
            
            # 删除实验目录
            experiment_path = getExperimentPath(experiment_name)
            shutil.rmtree(experiment_path)

            #删除项目实验目录
            PROJ_SETTINGS.removeExperiment(experiment_name)

            # 从模型中删除实验
            if self.model.remove_experiment(self.current_selected_index.row()):
                # 清空描述显示
                self.experiments_desc_l.setText("")
                self.current_selected_index = None
                
                # 删除后选择相邻实验
                # 如果有剩余实验，选择删除位置的实验（如果删除的是最后一个，则选择前一个）
                if self.model.rowCount() > 0:
                    # 如果删除的不是最后一个实验，选择当前索引的实验
                    # 如果删除的是最后一个实验，选择新的最后一个实验
                    if deleted_index_row < self.model.rowCount():
                        new_index = self.model.index(deleted_index_row)
                    else:
                        new_index = self.model.index(self.model.rowCount() - 1)
                    
                    self.experiments_show_lv.setCurrentIndex(new_index)
                    self.on_experiment_selected(new_index)

    def editDescriptionFromLabel(self, event):
        """从描述标签编辑实验描述"""
        # 检查是否有选中的实验
        if self.current_selected_index is None:
            return
            
        self.desc_editing = True  # 标记正在编辑描述
        
        experiment_name = self.model.experiments[self.current_selected_index.row()]
        current_description = self.model.descriptions.get(experiment_name, "")
        
        # 创建文本编辑器替换描述标签
        text_edit = QTextEdit()
        text_edit.setStyleSheet("""
                    QTextEdit {
                                border: none;}""")
        text_edit.setPlainText(current_description)

        text_edit.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        
        # 获取描述标签的父级布局
        parent_layout = self.experiments_desc_l.parent().layout()
        if parent_layout:
            # 替换描述标签为文本编辑器
            text_edit.setParent(self.experiments_desc_l.parent())
            parent_layout.replaceWidget(self.experiments_desc_l, text_edit)
            self.experiments_desc_l.hide()
            text_edit.show()
            text_edit.setFocus()
            text_edit.selectAll()
        else:
            # 如果无法获取布局，则在标签位置显示编辑器
            text_edit.setParent(self.experiments_desc_l.parent())
            text_edit.setGeometry(self.experiments_desc_l.geometry())
            self.experiments_desc_l.hide()
            text_edit.show()
            text_edit.setFocus()
            text_edit.selectAll()
        
        # 连接完成编辑的信号
        def finish_editing():
            new_description = text_edit.toPlainText()
            # 恢复标签
            if parent_layout:
                parent_layout.replaceWidget(text_edit, self.experiments_desc_l)
            text_edit.deleteLater()
            self.experiments_desc_l.show()
            self.desc_editing = False  # 取消编辑标记
            
            # 检查描述是否有变化
            if new_description == current_description:
                return
            
            # 更新模型
            self.model.set_experiment_description(experiment_name, new_description)
            
            # 更新配置文件
            config_path = Path(self.project) / "experiments" / experiment_name / "SETTINGS.yaml"
            try:
                # 读取现有配置
                config = {}
                if config_path.exists():
                    config = yaml_load(config_path)
                
                # 更新描述
                config['description'] = new_description
                
                # 写入配置文件
                yaml_save(config_path, config)
                
                # 更新标签显示
                self.experiments_desc_l.setText(new_description)
                
            except Exception as e:
                QMessageBox.critical(self.parent(), "更新失败", f"更新实验描述失败: {str(e)}")
        
        # 连接信号
        # 失去焦点时完成编辑
        def focusOutEvent(event):
            finish_editing()
            QTextEdit.focusOutEvent(text_edit, event)
        
        text_edit.focusOutEvent = focusOutEvent
        
        # 回车键确认编辑
        def keyPressEvent(event):
            if event.key() in (Qt.Key_Return, Qt.Key_Enter) and event.modifiers() == Qt.NoModifier:
                finish_editing()
            elif event.key() == Qt.Key_Escape:
                # 恢复标签
                if parent_layout:
                    parent_layout.replaceWidget(text_edit, self.experiments_desc_l)
                text_edit.deleteLater()
                self.experiments_desc_l.show()
                self.desc_editing = False  # 取消编辑标记
            else:
                QTextEdit.keyPressEvent(text_edit, event)
        
        text_edit.keyPressEvent = keyPressEvent

    def startRenameExperiment(self):
        """开始重命名实验"""
        current_index = self.experiments_show_lv.currentIndex()
        if current_index.isValid():
            self.experiments_show_lv.edit(current_index)

    def selectExperimentByName(self, experiment_name):
        """
        根据实验名称选中对应的项
        
        Args:
            experiment_name (str): 要选中的实验名称
            
        Returns:
            bool: 如果成功选中返回True，否则返回False
        """
        if not experiment_name or experiment_name not in self.model.experiments:
            return False
            
        # 检查是否正在训练中，如果正在训练则禁止切换实验
        if LOGGER.training:
            QMessageBox.warning(self.parent(), "警告", "训练正在进行中，无法切换实验！")
            return False
            
        # 获取实验在列表中的索引
        row = self.model.experiments.index(experiment_name)
        index = self.model.index(row)
        
        # 选中该项
        self.experiments_show_lv.setCurrentIndex(index)
        # 触发选中事件
        self.on_experiment_selected(index)
        
        return True

    def show_context_menu(self, pos):
        index = self.experiments_show_lv.indexAt(pos)
        if not index.isValid():
            return
        experiment_name = self.model.experiments[index.row()]
        
        menu = QMenu(self.experiments_show_lv)
        if index.isValid():
            copy_exp_a = menu.addAction("复制")
            copy_exp_a.triggered.connect(lambda checked, exp=experiment_name: self.copyExperiment(exp))
            del_exp_a = menu.addAction("删除")
            del_exp_a.triggered.connect(self.removeExperiment)
            change_task_menu = QMenu("更改任务", menu)
            tasks = guess_dataset_task(PROJ_SETTINGS.dataset)
            for task in tasks:
                action = change_task_menu.addAction(task)
                action.setCheckable(True)
                if task == self.dataset.task:
                    action.setChecked(True)
                else:
                    action.setChecked(False)
                action.triggered.connect(lambda checked, t=task: self.change_task(t))
            menu.addMenu(change_task_menu)
            
            # 添加"在文件资源管理器中显示"选项
            show_in_explorer_a = menu.addAction("在文件资源管理器中显示")
            show_in_explorer_a.triggered.connect(lambda checked, exp=experiment_name: self.showInExplorer(exp))
        menu.exec(self.experiments_show_lv.mapToGlobal(pos))

    def showInExplorer(self, experiment_name):
        """在文件资源管理器中显示实验文件夹"""
        experiment_path = Path(self.project) / "experiments" / experiment_name
        if experiment_path.exists():
            # 使用QDesktopServices在文件管理器中打开路径
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(experiment_path)))
        else:
            QMessageBox.warning(self.parent(), "警告", f"实验路径不存在: {experiment_path}")

    def change_task(self, task):
        """更改当前选中实验的任务"""
        if self.current_selected_index is None or not self.current_selected_index.isValid():
            QMessageBox.information(self.parent(), "提示", "请先选择一个实验")
            return
            
        experiment_name = self.model.experiments[self.current_selected_index.row()]
        
        # 更新配置文件
        config_path = Path(self.project) / "experiments" / experiment_name / "SETTINGS.yaml"
        try:
            # 读取现有配置
            config = {}
            if config_path.exists():
                config = yaml_load(config_path)
            
            # 更新任务
            old_task = config.get('task', '')
            config['task'] = task
            
            # 写入配置文件
            yaml_save(config_path, config)
            
            # 更新模型
            self.model.set_experiment_task(experiment_name, task)
            
            # 如果任务发生变化，发出信号
            if old_task != task:
                self.Change_Task_Signal.emit(task)
                
        except Exception as e:
            QMessageBox.critical(self.parent(), "更新失败", f"更新实验任务失败: {str(e)}")
