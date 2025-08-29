import sys
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from APP.Data.sahi import createSliceDataset
from ultralytics.utils import ROOT, yaml_load, yaml_save
from APP import APP_ROOT, APP_SETTINGS, PROJ_SETTINGS, EXPERIMENT_SETTINGS
from APP.Design.ArgsQT_ui import Ui_Dialog
from APP.Utils import get_models, getExperimentPath
from APP.Frameless import FramelessDialog
from pathlib import Path
import yaml


class WheelEventFilter(QObject):
    """
    事件过滤器，用于禁用控件的滚轮事件
    """
    def eventFilter(self, obj, event):
        if event.type() == QEvent.Wheel:
            return True  # 阻止滚轮事件
        return super().eventFilter(obj, event)


class ArgsConfig(FramelessDialog):
    def __init__(self, parent, param_group, experiment_name, task, dataset):
        super().__init__(parent)
        self.ui = Ui_ArgsConfig(self, param_group=param_group, experiment_name=experiment_name, task=task, dataset=dataset)
        self.init_ui()
        self.eventConnect()
        self.ui.Dialog_title_l.setText(f"{task}: 参数配置{param_group}")
    
    def eventConnect(self):
        self.ui.Close_Signal.connect(lambda: self.done(1))

    def exec(self):
        super().exec()
        return self.ui.ok, self.ui.get_values()

class Ui_ArgsConfig(QObject, Ui_Dialog):
    Close_Signal = Signal()
    def __init__(self, parent, param_group, experiment_name, task, dataset):
        super().__init__()
        if parent:
            self.setupUi(parent)
        self.config = yaml_load(APP_ROOT /"APP" / "resources" / "cfg" / "cfg_status.yaml")
        self.widgets = {}
        self.group_boxes = {}
        self.param_group = param_group  # 指定要显示的参数组
        self.level_params = {}  # 存储各等级对应的参数列表
        self.experiment_name = experiment_name  # 实验名称
        self.task = task  # 任务类型参数
        self.ok = False
        self.dataset = dataset
        self.wheel_event_filter = WheelEventFilter()  # 创建滚轮事件过滤器实例
        
        # 初始化等级参数映射
        self.init_level_params()
        
        # 连接等级选择下拉框的信号
        self.Level_cbb.currentTextChanged.connect(self.on_level_changed)
        
        # 连接按钮信号
        self.Ok_pb.clicked.connect(self.on_ok_clicked)
        self.Reset_pb.clicked.connect(self.on_reset_clicked)
        self.Cancel_pb.clicked.connect(self.on_cancel_clicked)
        
        # 初始化配置控件
        self.init_config_widgets()
        
    def init_level_params(self):
        """
        初始化各等级对应的参数列表
        """
        # 获取等级参数配置
        self.level_params = {
            "初学者参数": self.config.get("初学者参数", []),
            "熟练参数": self.config.get("熟练参数", []),
            "大师参数": self.config.get("大师参数", [])
        }
        self.Level_cbb.setCurrentText(EXPERIMENT_SETTINGS["level"])
        
    def init_config_widgets(self, param_groups=None):
        """
        根据配置文件创建参数控件并填充到 Args_f 框架中
        """
        # 清除现有的控件
        self.clear_config_widgets()
        
        # 确定要显示的参数组
        if param_groups:
            self.param_group = param_groups
        elif not self.param_group:
            # 默认显示初学者参数
            self.param_group = "初学者参数"
        
        # 创建滚动区域
        scroll_area = QScrollArea(self.Args_f)
        scroll_area.setWidgetResizable(True)
        scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_area.setObjectName("args_scroll_area")
        
        # 创建容器widget
        container_widget = QWidget()
        layout = QVBoxLayout(container_widget)
        layout.setSpacing(10)
        layout.setContentsMargins(10, 10, 10, 10)
        
        # 确定要显示的参数组
        section = ""
        # 检查是否是功能类型参数组（如train, val等）
        if  self.param_group == "train":
            section = "训练参数"
        elif self.param_group == "val":
            section = "验证参数"
        elif self.param_group == "predict":
            section = "预测参数"
        elif self.param_group == "export":
            section = "导出参数"
        else:
            # 显示指定的参数组
            assert self.param_group in self.config, f"参数组 {self.param_group} 不存在于配置文件中"
            section = self.param_group
        
        
        
        # 根据当前等级进一步筛选参数
        current_level = self.Level_cbb.currentText() if self.Level_cbb else "初学者"
        level_param_names = self.level_params.get(f"{current_level}参数", [])
        # 全局参数
        section_group = {}
        global_section = self.config.get("全局参数", {})
        for global_group, global_param_list in global_section.items():
            section_group.update({global_group: global_param_list})
        # 如果有等级参数限制，则只显示属于该等级的参数
        if level_param_names:
            filtered_section = {}
            # 获取参数组的参数名称列表
            section_group.update(self.config.get(section, {}))  #基础参数、可视化参数、验证参数
            
            # 检查该参数组中的参数是否在当前等级参数列表中
            for group_name, param_name_list in section_group.items():
                filtered_section[group_name] = []
                for param_name in param_name_list:
                    if param_name in level_param_names:
                        filtered_section[group_name].append(param_name)
        
        # 如果提供了实验名称，则从实验配置文件加载参数值
        experiment_config = {}
        if self.experiment_name is not None:
            experiment_config = self.load_experiment_config(self.param_group)
        
        for group_name, param_name_list in filtered_section.items():
            # 根据参数组名称列表创建GroupBox
            group_box = self._create_group_box(group_name, param_name_list, experiment_config)
            if group_box:
                self.group_boxes[group_name] = group_box
                layout.addWidget(group_box)
        
        # 添加拉伸以使GroupBox在顶部对齐
        layout.addStretch(1)
        
        # 将容器widget设置为滚动区域的widget
        scroll_area.setWidget(container_widget)
        
        # 清理Args_f中现有的布局
        if self.Args_f.layout():
            QWidget().setLayout(self.Args_f.layout())
        
        # 创建布局并添加滚动区域到Args_f框架
        args_layout = QVBoxLayout(self.Args_f)
        args_layout.setContentsMargins(0, 0, 0, 0)
        args_layout.addWidget(scroll_area)
        
        # 保存滚动区域引用以便后续清理
        self.args_scroll_area = scroll_area
    
    def clear_config_widgets(self):
        """
        清除现有的配置控件
        """
        # 清空widgets和group_boxes字典
        self.widgets.clear()
        self.group_boxes.clear()
        
        # 移除Args_f中现有的布局和控件
        if hasattr(self, 'args_scroll_area'):
            self.args_scroll_area.deleteLater()
            delattr(self, 'args_scroll_area')
    
    def _create_group_box(self, group_name, group_configs, experiment_config=None):
        """
        创建单个GroupBox用于参数分组
        """
        if not group_configs:
            return None
            
        group_box = QGroupBox(group_name)
        layout = QVBoxLayout()
        layout.setSpacing(5)
        layout.setContentsMargins(10, 15, 10, 15)
        
        # 为每个参数创建控件
        # section_config 是参数名称列表，需要根据名称查找具体配置
        for param_name in group_configs:
            # 根据参数名称查找参数配置
            param_config = self.config[param_name]
            if not param_config:
                continue
                
            # 如果指定了任务，只显示适用于"All"或指定任务的参数
            param_task = param_config.get('task', 'All')
            if self.task and param_task != 'All' and self.task not in param_task:
                continue
                
            widget = self._create_param_widget(param_name, param_config, experiment_config)
            if widget:
                layout.addWidget(widget)
        
        group_box.setLayout(layout)
        return group_box
    
    def _create_param_widget(self, param_name, param_config, experiment_config=None):
        """
        根据参数配置创建对应的控件，使用Frame包装参数控件
        """
        # 创建Frame用于包装参数控件
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setFrameShadow(QFrame.Shadow.Raised)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(5, 5, 5, 5)
        layout.setSpacing(2)
        
        # 创建水平布局用于参数控件
        h_layout = QHBoxLayout()
        h_layout.setContentsMargins(0, 0, 0, 0)
        
        # 获取参数名
        param_display_name = param_config.get('name', param_name)
        
        # 创建参数标签，使用参数的name属性作为显示名称
        label = QLabel(param_display_name)
        label.setToolTip(param_name)
        label.setMinimumWidth(160)
        h_layout.addWidget(label)
        
        # 根据widgetType创建对应的控件
        widget_type = param_config.get('widgetType', '')
        widget = None
        
        
        # 从实验配置中获取参数值，如果不存在则使用默认值
        if experiment_config and param_name in experiment_config:
            default_value = experiment_config[param_name]
        else:
            default_value = param_config.get('default', '')
        
        if widget_type == 'QLineEdit':
            widget = QLineEdit()
            # 根据edit属性设置是否可编辑
            if not param_config.get('edit', True):
                widget.setReadOnly(True)
            if default_value is not None:
                widget.setText(str(default_value))
            widget.setMinimumWidth(200)
            widget.editingFinished.connect(lambda: widget.setText(str(self.parse_value(param_name, widget)).replace("(", "").replace(")", "").replace("[", "").replace("]", "")))
            if param_config.get("changed", None):
                widget.editingFinished.connect(lambda: self.value_changed(param_name))
        elif widget_type == 'QSpinBox':
            widget = QSpinBox()
            # 根据edit属性设置是否可编辑
            if not param_config.get('edit', True):
                widget.setReadOnly(True)
            widget.setMinimum(param_config.get('min', 0))
            widget.setMaximum(param_config.get('max', 100))
            widget.setValue(int(default_value) if default_value is not None else param_config.get('default', 0))
            widget.setMinimumWidth(120)
            # 安装滚轮事件过滤器
            widget.installEventFilter(self.wheel_event_filter)
            if param_config.get("changed", None):
                widget.valueChanged.connect(lambda: self.value_changed(param_name))
            
        elif widget_type == 'QDoubleSpinBox':
            widget = QDoubleSpinBox()
            # 根据edit属性设置是否可编辑
            if not param_config.get('edit', True):
                widget.setReadOnly(True)
            widget.setMinimum(param_config.get('min', 0.0))
            widget.setMaximum(param_config.get('max', 1.0))
            # 根据decimal属性设置小数点位数
            widget.setDecimals(param_config.get('decimal', 2))
            widget.setSingleStep(param_config.get("step", 0.1))
            widget.setValue(float(default_value) if default_value is not None else param_config.get('default', 0.0))
            widget.setMinimumWidth(120)
            # 安装滚轮事件过滤器
            widget.installEventFilter(self.wheel_event_filter)
            if param_config.get("changed", None):
                widget.valueChanged.connect(lambda: self.value_changed(param_name))
            
        elif widget_type == 'QCheckBox':
            widget = QCheckBox()
            widget.setChecked(bool(default_value) if default_value is not None else param_config.get('default', False))
            # 根据edit属性设置是否可编辑
            if not param_config.get('edit', True):
                widget.setEnabled(False)
            widget.setMinimumSize(QSize(28,28))
            widget.setMaximumSize(QSize(28,28))
            if param_config.get("changed", None):
                widget.checkStateChanged.connect(lambda: self.value_changed(param_name))
            
        elif widget_type == 'QComboBox':
            widget = QComboBox()
            if param_config.get('edit', False):
                widget.setEditable(True)
                widget.lineEdit().editingFinished.connect(lambda: widget.setEditText(str(self.parse_value(param_name, widget)).replace("(", "").replace(")", "").replace("[", "").replace("]", "")))
            items = param_config.get('items', [])
            if items:
                if isinstance(items, (list, tuple)):
                    widget.addItems([str(item) for item in items])
                elif isinstance(items, dict):
                    items_ind = param_config.get("items_index", None)
                    if items_ind:
                        try:
                            for ind in items_ind:   #多层索引数组
                                ind = eval(ind)
                                if ind:
                                    items = items[ind]
                            widget.addItems([str(item) for item in items])
                        except Exception as e:
                                QMessageBox.critical(self.parent(), "参数解析错误", f"参数{param_display_name}在解析items_index时出错：\n{e}")

            
                
            if default_value is not None:
                if str(default_value) in [str(item) for item in items]:
                    widget.setCurrentText(str(default_value))
                elif param_config.get('edit', False):
                    widget.setEditText(str(default_value))
            else:
                default_value = param_config.get('default', '')
                if default_value is not None:
                    if str(default_value) in [str(item) for item in items]:
                        widget.setCurrentText(str(default_value))
                    elif param_config.get('edit', False):
                        widget.setEditText(str(default_value))
                        
            if param_config.get('browsable', False):
                widget.setMinimumWidth(200)
            else:
                widget.setMinimumWidth(120)
            # 为所有组合框安装滚轮事件过滤器
            widget.installEventFilter(self.wheel_event_filter)
            
        
        if widget:
            widget.setObjectName(param_name)
            widget.setStyleSheet("""
                                font: 12px;
                                 """)
            self.widgets[param_name] = widget
            h_layout.addWidget(widget)
            
            # 如果参数具有browsable属性且为true，则添加浏览按钮
            if param_config.get('browsable', False):
                browse_button = QPushButton("...")
                browse_button.setObjectName(f"{param_name}_browse")
                browse_button.setMinimumWidth(30)
                browse_button.setMaximumHeight(20)
                browse_button.clicked.connect(lambda _, w=widget, p=param_name: self._browse_file(w, p))
                h_layout.addWidget(browse_button)

            # 添加显示默认值的标签
            default_val = param_config.get('default', '')
            if default_val is not None and default_val != '':
                default_label = QLabel(f"i.e.   {default_val}")
                default_label.setObjectName(f"i_e_{param_name}")
                h_layout.addWidget(default_label)
            
            h_layout.addStretch(1)
            layout.addLayout(h_layout)
            
            # 添加参数描述
            description = param_config.get('description', '')
            if description:
                desc_label = QLabel(description)
                desc_label.setObjectName(f"desc_{param_name}")
                desc_label.setWordWrap(True)
                layout.addWidget(desc_label)
            
            return frame
            
        return None
    
    def _browse_file(self, widget, param_name):
        """
        浏览文件并设置参数值
        """
        # 根据参数类型设置不同的文件过滤器
        if param_name == "model":
            file_filter = "模型文件 (*.pt *.pth *.yaml *.yml)"
            dialog_title = "选择模型文件"
        elif param_name == "data":
            file_filter = "数据配置文件 (*.yaml *.yml)"
            dialog_title = "选择数据配置文件"
        elif param_name == "pretrained":
            file_filter = "预训练模型 (*.pt *.pth)"
            dialog_title = "选择预训练模型"
        elif param_name == "source":
            file_filter = "图像/视频文件 (*)"
            dialog_title = "选择图像或视频文件"
        else:
            file_filter = "所有文件 (*)"
            dialog_title = "选择文件"
        
        # 打开文件选择对话框
        file_path, _ = QFileDialog.getOpenFileName(
            None, 
            dialog_title,
            "",  # 初始目录
            file_filter
        )
        
        # 如果用户选择了文件，则更新控件值
        if file_path:
            if isinstance(widget, QLineEdit):
                widget.setText(file_path)
            elif isinstance(widget, QComboBox) and widget.isEditable():
                widget.setEditText(file_path)
    
    def on_level_changed(self, level_text):
        """
        当等级选择改变时的处理函数
        """
        # 重新初始化配置控件，根据新的等级筛选参数
        self.init_config_widgets()
        EXPERIMENT_SETTINGS.update({"level": level_text})
    
    

    def value_changed(self, name):
        def ops_handle(self, ops):
            eval(ops)
        
        def if_handle(self, if_ops):
            if eval(if_ops["expression"]):
                for name, ops in if_ops.items():
                    if name.startswith("if"):
                        if_handle(self, ops)
                    elif name.startswith("ops"):
                        ops_handle(self, ops)
                

        param_config = self.config[name]
        if param_config.get("changed", None):
            for name, ops in param_config["changed"].items():
                if name.startswith("if"):
                    if_handle(self, ops)
                elif name.startswith("ops"):
                    ops_handle(self, ops)
                
            

    def parse_value(self,name, widget):
        if isinstance(widget, QLineEdit):
            value = widget.text()
        elif isinstance(widget, QComboBox):
            value = widget.currentText()
        types = [t.strip() for t in self.config[name]["type"].split("|")]
        convert_value = None
        msg = ""
        if "optional" in types and value in ("", "None"):
            return None
        for t in types:
            try:
                if t == "bool":
                    assert value.lower() in ("false", "true"), f"{value}应是False、 True其中之一"
                    convert_value = eval(value.capitalize())
                if t == "int":
                    assert "." not in value, f"{value}存在."
                    convert_value = int(value)
                elif t == "float":
                    assert "." in value, f"{value}不存在."
                    convert_value = float(value)
                elif t == "string":
                    assert value.lower() not in ("false", "true"), f"{value}应不属于False / True"
                    convert_value = str(value)
                elif t.startswith("list"):
                    assert "," in value or "，" in value, "输入列表格式不存在逗号"
                    if t == "list[bool]":
                        convert_value = []
                        for v in value.replace("，", ",").split(","):
                            assert value.lower() in ("false", "true"), f"{value}应是False、 True其中之一"
                            convert_value.append(eval(value.capitalize()))
                    elif t == "list[int]":
                        convert_value = [int(v) for v in value.replace("，", ",").split(",")]
                    elif t == "list[float]":
                        convert_value = [float(v) for v in value.replace("，", ",").split(",")]
                    elif t == "list[string]":
                        for v in value.replace("，", ",").split(","):
                            assert value.lower() not in ("false", "true"), f"{value}应不属于False / True"
                        convert_value = [str(v) ]
                return convert_value
            except Exception as e:
                convert_value = None
                msg += f"{t}:{e}\n"
        QMessageBox.critical(self.parent(), "参数错误", f"参数{name}格式错误：\n{msg}")
        return None
        
            
    
    def get_value(self, name):
        widget = self.widgets[name]
        param_config = self.config.get(name, None)
        if not param_config:
            return None
        if isinstance(widget, QLineEdit):
            value = self.parse_value(name, widget)
        elif isinstance(widget, QSpinBox):
            value = widget.value()
        elif isinstance(widget, QDoubleSpinBox):
            value = widget.value()
        elif isinstance(widget, QCheckBox):
            value = widget.isChecked()
        elif isinstance(widget, QComboBox):
            value = self.parse_value(name, widget)
        return value
    
    def get_values(self):
        """
        获取所有参数的当前值
        """
        values = {}
        for name in self.widgets.keys():
            values[name] = self.get_value(name)
        return values
    
    def set_values(self, values):
        """
        设置参数值
        """
        # 如果values为空，则重置为默认值
        is_reset = not bool(values)
        
        for name, widget in self.widgets.items():
            # 获取参数配置信息以获取默认值
            default_value = None
            param_config = self.config[name]
            
            if param_config:
                default_value = param_config.get('default', '')
            
            if isinstance(widget, QLineEdit):
                if is_reset:
                    widget.setText(str(default_value) if default_value is not None else "")
                elif name in values:
                    widget.setText(str(values[name]))
                    
            elif isinstance(widget, QSpinBox):
                if is_reset:
                    widget.setValue(int(default_value) if default_value is not None else 0)
                elif name in values:
                    widget.setValue(int(values[name]))
                    
            elif isinstance(widget, QDoubleSpinBox):
                if is_reset:
                    widget.setValue(float(default_value) if default_value is not None else 0.0)
                elif name in values:
                    widget.setValue(float(values[name]))
                    
            elif isinstance(widget, QCheckBox):
                if is_reset:
                    widget.setChecked(bool(default_value) if default_value is not None else False)
                elif name in values:
                    widget.setChecked(bool(values[name]))
                    
            elif isinstance(widget, QComboBox):
                if is_reset:
                    if default_value is not None:
                        # 检查默认值是否在项目列表中
                        items = [widget.itemText(i) for i in range(widget.count())]
                        if str(default_value) in items:
                            widget.setCurrentText(str(default_value))
                        elif widget.isEditable():
                            widget.setEditText(str(default_value))
                elif name in values:
                    if widget.isEditable():
                        widget.setEditText(str(values[name]))
                    else:
                        widget.setCurrentText(str(values[name]))
    
    def on_ok_clicked(self):
        """
        点击确定按钮时的处理函数
        保存当前参数配置到实验配置文件中
        """
        # 获取当前所有参数值
        config_values = self.get_values()

        # 保存参数到实验配置文件
        self.save_experiment_config(config_values)
        
        self.ok = True
        # 关闭对话框
        self.Close_Signal.emit()
    
    def on_reset_clicked(self):
        """
        点击重置按钮时的处理函数
        将所有参数重置为默认值
        """
        # 创建一个空字典来触发使用默认值
        default_values = {}
        
        # 设置空字典，这将导致所有控件使用默认值
        self.set_values(default_values)
    
    def on_cancel_clicked(self):
        """
        点击取消按钮时的处理函数
        直接关闭对话框，不保存任何更改
        """
        # 直接关闭对话框
        self.Close_Signal.emit()
    

    
    def load_experiment_config(self, param_group):
        """
        从实验配置文件加载参数值并返回配置字典
        """
        # 即使experiment_name是空字符串也应该尝试加载配置
        # getExperimentPath函数可以处理空字符串的情况
        if self.experiment_name is None:
            return {}
            
        # 获取实验路径
        experiment_path = getExperimentPath(self.experiment_name)
        config_path = Path(experiment_path) / "cfgs" / f"{param_group}_cfg.yaml"
        global_path = Path(experiment_path) / "cfgs" / "global_cfg.yaml"
            
        # 加载实验配置文件
        try:
            experiment_config = yaml_load(config_path) if config_path.exists() else {}
            global_config = yaml_load(global_path) if global_path.exists() else {}
            # 合并
            if global_config:
                experiment_config.update(global_config)
            return experiment_config if experiment_config else {}
        except Exception as e:
            print(f"加载实验配置文件失败: {e}")
            return {}
    def save_experiment_config(self, config_values):
        """
        保存参数到实验配置文件中，不影响未显示的参数
        """
        # 如果没有实验名称，则不保存
        if not self.experiment_name:
            return
        
        global_values = {}
        for global_group in self.config["全局参数"].keys():
            if global_group in config_values:
                global_values[global_group] = config_values.pop(global_group)
            
        # 获取实验路径
        experiment_path = getExperimentPath(self.experiment_name)
        config_path = Path(experiment_path) / "cfgs" / f"{self.param_group}_cfg.yaml"
        global_path = Path(experiment_path) / "cfgs" / "global_cfg.yaml"
        
        # 确保目录存在
        config_path.parent.mkdir(parents=True, exist_ok=True)

        if config_path.exists():
            # 如果全局配置文件存在，则加载全局配置
            try:
                existing_global = yaml_load(global_path)
            except Exception as e:
                print(f"读取全局配置文件失败: {e}")
                existing_global = {}
        else:
            existing_global = {}
        
        # 如果配置文件已存在，则先加载现有配置
        if config_path.exists():
            try:
                existing_config = yaml_load(config_path)
            except Exception as e:
                print(f"读取现有配置文件失败: {e}")
                existing_config = {}
        else:
            existing_config = {}
        
        # 合并配置：用新值更新现有配置，但不影响未显示的参数
        existing_config.update(config_values)
        existing_global.update(global_values)
        
        # 保存配置到文件
        try:
            yaml_save(config_path, existing_config)
            yaml_save(global_path, existing_global)
        except Exception as e:
            print(f"保存配置文件失败: {e}")
    
    