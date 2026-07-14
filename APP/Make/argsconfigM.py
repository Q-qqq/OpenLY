import copy
import sys
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from APP.Data.sahi import createSliceDataset
from ultralytics_old.utils import ROOT, yaml_load, yaml_save
from APP import APP_ROOT, APP_SETTINGS, PROJ_SETTINGS, EXPERIMENT_SETTINGS
from APP.Design.ArgsQT_ui import Ui_Dialog
from APP.Utils import get_models, getExperimentPath
from APP.Frameless import FramelessDialog
from APP.Make.message_dialogM import MessageDialog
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
    
    def keyPressEvent(self, event):
        """
        重写keyPressEvent方法，阻止回车键关闭对话框的默认行为
        """
        # 拦截回车键和小键盘回车键事件
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            # 不处理回车键事件，直接返回，避免触发默认按钮行为
            return
        # 对于其他按键，调用父类的处理方法
        super().keyPressEvent(event)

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
        self.experiment_config = {}
        self.task = task  # 任务类型参数
        self.ok = False
        self.dataset = dataset
        self.wheel_event_filter = WheelEventFilter()  # 创建滚轮事件过滤器实例
        
        # 禁用按钮的自动默认行为，防止按回车键触发确定按钮
        self.Ok_pb.setAutoDefault(False)
        self.Ok_pb.setDefault(False)
        self.Reset_pb.setAutoDefault(False)
        self.Cancel_pb.setAutoDefault(False)
        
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

        # 创建连接事件
        self.create_change_connect_event()
        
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
        if self.experiment_name is not None:
            self.experiment_config = self.load_experiment_config(self.param_group)
        
        for group_name, param_name_list in filtered_section.items():
            # 根据参数组名称列表创建GroupBox
            group_box = self._create_group_box(group_name, param_name_list)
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
    
    def _create_group_box(self, group_name, group_configs):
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
                
            widget = self._create_param_widget(param_name, param_config)
            if widget:
                layout.addWidget(widget)
        
        group_box.setLayout(layout)
        return group_box

    def get_default_value(self, name):
        if self.experiment_config and name in self.experiment_config:
            return self.experiment_config[name]
        else:
            return self.config[name].get('default', '')
        
    
    def _create_param_widget(self, param_name, param_config):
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
        default_value = self.get_default_value(param_name)
        
        if widget_type == 'QLineEdit':
            widget = QLineEdit()
            # 根据edit属性设置是否可编辑
            if not param_config.get('edit', True):
                widget.setReadOnly(True)
            if default_value is not None:
                widget.setText(str(default_value))
            widget.setMinimumWidth(200)
            widget.editingFinished.connect(lambda: widget.setText(str(self.parse_value(param_name, widget)).replace("(", "").replace(")", "").replace("[", "").replace("]", "")))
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
            
        elif widget_type == 'QCheckBox':
            widget = QCheckBox()
            widget.setChecked(bool(default_value) if default_value is not None else param_config.get('default', False))
            # 根据edit属性设置是否可编辑
            if not param_config.get('edit', True):
                widget.setEnabled(False)
            widget.setMinimumSize(QSize(28,28))
            widget.setMaximumSize(QSize(28,28))

            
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
                            for ind in items_ind:
                                if ind.startswith("self"):
                                    ind = getattr(self, ind.split(".")[1])
                                elif ind in self.config:
                                    ind = self.get_default_value(ind)
                                if ind and ind in items:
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

             # 创建类型标签
            type_label = QLabel(f"({param_config.get('type', '')})")
            type_label.setObjectName(f"type_{param_name}")
            type_label.setMinimumWidth(80)
            h_layout.addWidget(type_label)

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
    
    def create_change_connect_event(self):
        """
        创建参数变化连接事件
        
        为配置中的参数变化连接事件建立信号槽连接。主要处理三组件组合：
        ComboBox1::ComboBox2::CheckBox，当ComboBox1的文本改变或者CheckBox状态改变时，
        触发cbb_cbb_cb_changed函数更新ComboBox2的内容。
        
        该函数会遍历配置文件中定义的所有参数变化连接事件，并为有效的组件组合建立连接。
        只有当三个组件都存在且类型匹配时（ComboBox+ComboBox+CheckBox），才会建立连接。
        """
        connects = self.config["参数变化连接事件"]
        for connect in connects:
            widgets_name = connect.split("::")
            if not all([widget_name in self.widgets for widget_name in widgets_name]):
                continue #有控件不存在
            if len(widgets_name) == 3:
                widget1 = self.widgets[widgets_name[0]]
                widget2 = self.widgets[widgets_name[1]]
                widget3 = self.widgets[widgets_name[2]]
                if isinstance(widget1, QComboBox) and isinstance(widget2, QComboBox) and isinstance(widget3, QCheckBox):
                    widget1.currentTextChanged.connect(lambda: self.cbb_cbb_cb_changed(widgets_name[0], widgets_name[1], widgets_name[2]))
                    widget3.checkStateChanged.connect(lambda: self.cbb_cbb_cb_changed(widgets_name[0], widgets_name[1], widgets_name[2]))
                    self.cbb_cbb_cb_changed(widgets_name[0], widgets_name[1], widgets_name[2])
    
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
        req = MessageDialog.question(self.parent(), "提示", "是否保存当前已编辑参数")
        if not req:  # 用户关闭了弹窗（点击了X按钮）
            self.Level_cbb.currentTextChanged.disconnect(self.on_level_changed)
            self.Level_cbb.setCurrentText(EXPERIMENT_SETTINGS["level"])
            self.Level_cbb.currentTextChanged.connect(self.on_level_changed)
            return
        if req == QDialogButtonBox.StandardButton.Yes:
            self.save_experiment_config(self.get_values())
        self.init_config_widgets()
        EXPERIMENT_SETTINGS.update({"level": level_text})
    
    def parse_eval(self, eval_value):
        """解析字符串变量， 如self.task"""
        value = None
        if eval_value.startswith("self"):
            value = getattr(self, eval_value.split(".")[1])
        elif eval_value in self.widgets:
            value = self.get_value(eval_value)
        return value

    def cbb_cbb_cb_changed(self, changed_cbb_name, change_cbb_name, limit_cb_name):
        """
        处理ComboBox联动变化的函数
        
        当一个ComboBox的选项发生变化时，根据配置和限制条件更新另一个ComboBox的选项列表。
        此函数实现了三个控件之间的联动逻辑：
        1. 被改变的ComboBox（changed_cbb_name）
        2. 待改变的ComboBox（change_cbb_name）
        3. 限制是否改变的checkbox（limit_cb_name）
        
        Args:
            changed_cbb_name (str): 触发变化的ComboBox控件名称
            change_cbb_name (str): 需要被更新的ComboBox控件名称
            limit_cb_name (str): 限制条件复选框的名称
            
        Returns:
            None: 此函数不返回任何值
        """
        changed_cbb = self.widgets.get(changed_cbb_name, None)   #被改变的ComBoBox
        change_cbb = self.widgets.get(change_cbb_name, None)  #待改变的ComboBox
        limit_cb = self.widgets.get(limit_cb_name, None)   #限制是否改变的checkbox
        if changed_cbb is None or change_cbb is None or limit_cb is None:
            return
        parame_config = self.config[change_cbb_name]
        items_index = parame_config.get("items_index", None)
        # 检查连接关系是否正确
        if changed_cbb_name not in items_index:
            QMessageBox.critical(self.parent(), "错误", f"连接关系错误：{change_cbb_name}的索引{items_index}不包含{changed_cbb_name}")
            return
        items = copy.deepcopy(parame_config["items"])
        # 根据索引配置处理联动逻辑
        for ind in items_index:
            if ind != changed_cbb_name:
                ind = self.parse_eval(ind)
                if ind:
                    items = items[ind]
                continue
            # 根据限制条件复选框的状态更新目标ComboBox的选项
            old_param_name = change_cbb.currentText()
            change_cbb.clear()
            if not limit_cb.isChecked():
                cb_index = limit_cb_name +"_nocheck"
                if cb_index in items:
                    change_cbb.addItems(items[cb_index])
                else:
                    change_cbb.addItems(items[changed_cbb.currentText()])
            else:
                cb_index = limit_cb_name +"_check"
                if cb_index in items:
                    change_cbb.addItems(items[cb_index])
                else:
                    change_cbb.addItems(items[change_cbb.currentText()])
            if old_param_name in [change_cbb.itemText(i) for i in range(change_cbb.count())]:
                change_cbb.setCurrentText(old_param_name)
            
        
    def parse_value(self, name, widget):
        """
        解析并转换控件的值为指定的数据类型
        
        根据控件类型获取文本值，然后根据配置中的类型信息将文本值转换为相应的数据类型。
        支持的数据类型包括：bool、int、float、string以及各种list类型。
        
        Args:
            name (str): 参数名称
            widget (QLineEdit|QComboBox): 控件对象，可以是文本输入框或下拉框
            
        Returns:
            转换后的值，如果转换失败或值为空则返回None
        """
        if isinstance(widget, QLineEdit):
            value = widget.text()
        elif isinstance(widget, QComboBox):
            value = widget.currentText()
        types = [t.strip() for t in self.config[name]["type"].split("|")]
        convert_value = None
        msg = ""
        # 处理可选参数的特殊情况
        if "optional" in types and value in ("", "None"):
            return None
        # 尝试按配置中的类型逐一转换值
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
        return self.get_default_value(name)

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
        for global_group, group_args in self.config["全局参数"].items():
            for arg in group_args:
                if arg in config_values:
                    global_values[arg] = config_values.pop(arg)
            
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
