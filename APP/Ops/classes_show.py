from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP.Label.utils import generate_distinct_colors
from APP.Data.datasets import Dataset

class ClassItemModel(QStandardItemModel):
    """支持拖拽排序的类别模型"""
    
    def __init__(self, dataset=None, parent=None):
        super().__init__(parent)
        self.dataset = dataset
        
    def setDataset(self, dataset):
        """设置数据集引用"""
        self.dataset = dataset
    
    def supportedDropActions(self):
        """返回支持的拖拽操作"""
        return Qt.MoveAction
    
    def flags(self, index):
        """设置模型项的标志"""
        default_flags = super().flags(index)
        
        # 最后一项（添加按钮）不允许拖拽
        if index.isValid() and index.row() < self.rowCount() - 1:
            return Qt.ItemIsDragEnabled | Qt.ItemIsDropEnabled | default_flags
        elif index.isValid() and index.row() == self.rowCount() - 1:
            # 添加按钮只允许放置，不允许拖拽
            return Qt.ItemIsDropEnabled | default_flags
        else:
            return Qt.ItemIsDropEnabled | default_flags
    
    def dropMimeData(self, data, action, row, column, parent):
        """处理拖拽放下的数据"""
        if not data.hasFormat("application/x-qabstractitemmodeldatalist"):
            return False

        # 如果没有指定行号，使用父项的行号
        if row == -1:
            if parent.isValid():
                row = parent.row()
            else:
                return False
                
        # 阻止将项目拖拽到添加按钮上（最后一行）
        if row >= self.rowCount() - 1:
            return False
            
        # 获取拖拽前的原始顺序
        if not (self.dataset and self.classes_view and self.classes_view.delegate):
            return super().dropMimeData(data, action, row, column, parent)

        # 保存原始名称列表
        original_names = self.dataset.data["names"]
        
        # 获取源行（正在被拖拽的行）
        source_index = self.classes_view.classes_lv.currentIndex()
        source_row = source_index.row() if source_index.isValid() else -1
        
        # 如果源行无效或正在拖拽添加按钮，则不允许
        if source_row < 0 or source_row >= len(original_names):
            return False
        
        req = QMessageBox.information(None, 
                                      "种类排序", 
                                      f"请确定是否将\n种类{original_names[source_row]}\n" + \
                                      f"移动到\n种类{original_names[row]}\n" + \
                                      f"{'下方'* (source_row < row)}{'上方'* (source_row > row)}", 
                                      QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        if req != QMessageBox.StandardButton.Ok:
            return False
        # 执行拖拽操作
        result = super().dropMimeData(data, action, row, column, parent)
        
        # 如果拖拽成功，则更新数据集中的类别顺序
        if result and action == Qt.MoveAction:
            self.dataset.changeClass(source_row, row)
            new_names_list = self.dataset.data["names"]
            self.classes_view.update_classes()

            # 重要：更新模型中的项目以匹配新的顺序
            # 清除除最后一行外的所有行，然后重新添加
            count = self.rowCount()
            if count > 0:
                # 移除所有数据行，但保留"添加按钮"行（最后一行）
                # 先保存添加按钮项
                add_button_item = self.takeRow(self.rowCount() - 1)[0]
                
                # 移除所有剩余的数据行
                while self.rowCount() > 0:
                    self.removeRow(0)
                
                # 重新添加项目，按照新顺序
                for i in range(len(new_names_list)):
                    self.appendRow(QStandardItem(""))
                    
                # 重新添加"添加按钮"项
                self.appendRow(add_button_item)
                    
        return result

class ClassStyleDelegate(QStyledItemDelegate):
    # 定义一个信号，当编辑完成时发出
    editingFinished = Signal(int, str)  # 行号, 新文本
    
    def __init__(self, names, parent=None):
        super().__init__(parent)
        self.hover_row = -1  # 悬停列
        self.setNames(names)
    
    def setNames(self, names):
        self.names = names
        self.colors = generate_distinct_colors(len(self.names))
        
    def paint(self,painter: QPainter, option, index: QModelIndex | QPersistentModelIndex):
        """绘制列表项"""
        # 只渲染可见项
        if not option.rect.intersects(self.parent().viewport().rect()):
            return
        if not index.isValid():
            return
        
        row = index.row()
        painter.save()
        
        # 使用 QStyle 绘制背景，以支持主题
        style = option.widget.style() if option.widget else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, option, painter, option.widget)
        
        
        # 根据状态设置颜色
        palette = option.palette
        if row == len(self.names):
            # 绘制添加按钮
            font = painter.font()
            font.setPointSize(20)
            painter.setFont(font)
            
            # 根据选中状态设置文本颜色

            text_color = palette.color(QPalette.ColorRole.Text)
                
            painter.setPen(text_color)
            painter.drawText(option.rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, "⊕")
        else:
            # 绘制普通类别项
            font = painter.font()
            font.setPointSize(12)
            painter.setFont(font)
            
            # 绘制颜色块
            color_rect = QRect(
                option.rect.x() + 5,
                option.rect.y() + 5,
                40,
                option.rect.height() - 10,
            )
            painter.fillRect(color_rect, QColor(*self.colors[row]))
            
            # 绘制序号
            painter.setPen(Qt.GlobalColor.black)
            painter.drawText(color_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, str(row))

            # 绘制种类名背景
            text_rect = QRect(
                option.rect.x() + 50,
                option.rect.y(),
                option.rect.width() - 50,
                option.rect.height()
            )
            
            # 绘制种类名背景，使用半透明颜色
            # if option.state & QStyle.StateFlag.State_Selected:
            #     bg_color = palette.color(QPalette.Highlight)
            #     bg_color.setAlpha(150)
            # else:
            #     bg_color = palette.color(QPalette.Base)
            #     bg_color.setAlpha(150)
            # painter.fillRect(text_rect, bg_color)
            
            # 绘制种类名文本
            text_color = palette.color(QPalette.Text)
            painter.setPen(text_color)
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, self.names[row])
        
        painter.restore()
    
    def sizeHint(self, option, index):
        return QSize(150, 30)  # 返回缩略图大小
    
    def createEditor(self, parent, option, index):
        """创建编辑器"""
        row = index.row()
        # 最后一行是添加按钮，不能编辑
        if row == len(self.names):
            return None
            
        editor = QLineEdit(parent)

        
        editor.setStyleSheet(f"""
            QLineEdit {{
                border-radius: 4px;
                padding: 2px;
                font-size: 15px;
            }}
        """)
        return editor
    
    def setEditorData(self, editor, index):
        """设置编辑器的初始数据"""
        row = index.row()
        if row < len(self.names):
            editor.setText(self.names[row])
    
    def setModelData(self, editor, model, index):
        """将数据从编辑器保存到模型"""
        row = index.row()
        new_text = editor.text()
        # 发出信号通知编辑完成
        self.editingFinished.emit(row, new_text)
        # 注意：实际更新数据由ClassesView处理，这里只发出信号

    def updateEditorGeometry(self, editor, option, index):
        """设置编辑器的位置和大小"""
        text_rect = QRect(
            option.rect.x() + 50,
            option.rect.y(),
            option.rect.width() - 50,
            option.rect.height()
        )
        editor.setGeometry(text_rect)

class ClassesView(QObject):
    """处理img_label和classes_lv的交互逻辑"""
    classesChanged = Signal(list)
    def __init__(self, parent, dataset:Dataset, classes_lv:QListView):
        super().__init__(parent)
        self.dataset = dataset
        self.classes_lv = classes_lv
        self._fixed = False
        self.model = ClassItemModel()
        self.model.classes_view = self  # 添加反向引用
        self.model.setDataset(dataset)
        self.classes_lv.setModel(self.model)
         # 添加上下文菜单策略设置
        self.classes_lv.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.classes_lv.customContextMenuRequested.connect(self.show_context_menu)
        self.classes_lv.setMaximumWidth(0)
        self.classes_lv.horizontalScrollBar().hide()
        
        # 启用双击编辑
        self.classes_lv.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | 
                                       QAbstractItemView.EditTrigger.EditKeyPressed)
        
        # 启用拖拽功能
        self.classes_lv.setDragEnabled(True)
        self.classes_lv.setAcceptDrops(True)
        self.classes_lv.setDropIndicatorShown(True)
        self.classes_lv.setDefaultDropAction(Qt.MoveAction)
        self.classes_lv.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        
        # 保存动画对象，防止被销毁
        self.open_animation = None
        self.close_animation = None

        self.eventConnect()
    
    def init_project(self):
        self.delegate = ClassStyleDelegate(self.dataset.data["names"], self.classes_lv)
        self.classes_lv.setItemDelegate(self.delegate)
        # 连接编辑完成信号
        self.delegate.editingFinished.connect(self.onEditingFinished)
        
        # 清空模型中的现有项目
        self.model.removeRows(0, self.model.rowCount())
        
        ns = len(self.dataset.data["names"])
        for i in range(ns+1):  #最后一项 + 用于添加种类
            self.model.appendRow(QStandardItem(""))
    

    def eventConnect(self):
        self.classes_lv.installEventFilter(self)
        self.classes_lv.clicked.connect(self.addSelected)
    
    def fixed(self):
        self._fixed = not self._fixed
    def show(self, cls):
        # 获取模型索引 
        index = self.model.index(cls,  0)
        if index.isValid():
            # 设置选中并滚动到可视区域 
            self.classes_lv.setCurrentIndex(index)
            self.classes_lv.scrollTo(index,  QListView.ScrollHint.PositionAtCenter)
       
        if self.classes_lv.width() == 170:
            self.close_()
        elif 0 < self.classes_lv.width() < 150:
            return
        else:
            self.classes_lv.setFixedWidth
            # 保存动画对象引用，防止被销毁
            self.open_animation = QPropertyAnimation(self.classes_lv, b"maximumWidth", self.classes_lv.parent())
            self.open_animation.setStartValue(self.classes_lv.maximumWidth())
            self.open_animation.setEndValue(170)
            self.open_animation.setDuration(500)   # 动画时长300ms
            self.open_animation.setEasingCurve(QEasingCurve.Type.OutCirc)
            self.open_animation.finished.connect(self.on_open_animation_finished)
            self.open_animation.start()
        
    
    def close_(self):
        # 保存动画对象引用，防止被销毁
        if not self._fixed:
            self.close_animation = QPropertyAnimation(self.classes_lv, b"maximumWidth", self.classes_lv.parent())
            self.close_animation.setStartValue(self.classes_lv.maximumWidth())
            self.close_animation.setEndValue(0)
            self.close_animation.setDuration(200)   # 动画时长300ms
            self.close_animation.finished.connect(self.on_close_animation_finished)
            self.close_animation.start()
    
    def on_open_animation_finished(self):
        """打开动画完成后的回调"""
        self.open_animation = None
    
    def on_close_animation_finished(self):
        """关闭动画完成后的回调"""
        self.close_animation = None

    def addSelected(self):
        cls = self.classes_lv.currentIndex().row()
        if cls == self.classes_lv.model().rowCount() - 1:
            self.addClass()
    
    def update_classes(self):
        names = self.dataset.data["names"]
        self.delegate.setNames(names)
        self.classesChanged.emit(names)

    def addClass(self):
        name, ok = QInputDialog.getText(self.parent(), "新增种类", "新种类名称：", text="")
        if ok and name != "":
            self.dataset.addClass(name)
            self.model.appendRow(QStandardItem(""))
            self.update_classes()
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空, 新增种类失败")
    
    def renameClasses(self):
        cls = self.classes_lv.currentIndex().row()
        name, ok = QInputDialog.getText(self.parent(), "重命名种类", "种类新名称：", text="")
        if ok and name != "":
            self.dataset.renameClass(cls, name)
            self.update_classes()
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空, 重命名种类失败")

    def deleteClass(self):
        cls = self.classes_lv.currentIndex().row()
        req = QMessageBox.information(self.parent(), 
                                      "删除种类", 
                                      f"请确定是否将种类{self.dataset.data["names"][cls]}删除\n" + \
                                        f"届时所有该种类标签将全部被删除\n" + \
                                        f"删除完的无标签图像将被视为OK类别\n" * (not self.dataset.use_classify) + \
                                            f"被删除标签图像将被转入未标注数据集" * self.dataset.use_classify,
                                        QMessageBox.StandardButton.Ok | QMessageBox.StandardButton.Cancel)
        if req != QMessageBox.StandardButton.Ok:
            return
        self.dataset.deleteClass(cls)
        self.model.removeRow(cls)
        self.update_classes()
    
    def upInsertClass(self):
        """向上插入"""
        name, ok = QInputDialog.getText(self.parent(), "向上插入新种类", "新种类名称：", text="")
        if ok and name != "":
            cls = self.classes_lv.currentIndex().row()
            self.dataset.insertClass(cls,name)
            self.model.appendRow(QStandardItem(""))
            self.update_classes()
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空, 新增种类失败")
        
    def downInsertClass(self):
        name, ok = QInputDialog.getText(self.parent(), "向下插入新种类", "新种类名称：", text="")
        if ok and name != "":
            cls = self.classes_lv.currentIndex().row()
            self.dataset.insertClass(cls+1,name)
            self.model.appendRow(QStandardItem(""))
            self.update_classes()
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空, 新增种类失败")


    def show_context_menu(self, pos):
        index = self.classes_lv.indexAt(pos)
        menu = QMenu(self.parent())
        fixed_a = QAction(menu, text="固定", checkable=True, checked=self._fixed)
        fixed_a.triggered.connect(self.fixed)
        if not index.isValid() or index.row() == self.classes_lv.model().rowCount()-1:
            menu.addAction(fixed_a)
        else:
            up_insert_cls_a = QAction(menu, text = "向上插入")
            down_insert_cls_a = QAction(menu, text = "向下插入")
            delete_cls_a = QAction(menu, text = "删除")
            

            up_insert_cls_a.triggered.connect(self.renameClasses)
            down_insert_cls_a.triggered.connect(self.downInsertClass)
            delete_cls_a.triggered.connect(self.deleteClass)
            

            if self.dataset.use_classify:
                menu.addActions([delete_cls_a, fixed_a])
            else:
                menu.addActions([up_insert_cls_a, down_insert_cls_a, delete_cls_a, fixed_a])
        menu.exec_(self.classes_lv.mapToGlobal(pos))


    def onEditingFinished(self, row, new_text):
        """处理编辑完成事件:重命名"""
        new_text = new_text.strip()
        names = self.dataset.data["names"]
        # 检查行号是否有效
        if row >= len(names):
            return
        
        # 检查文本是否为空
        if not new_text.strip():
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空")
            return
        
        if new_text in names:
            if new_text != names[row]:
                QMessageBox.warning(self.parent(), "提示", "种类名称已存在")
            return
        
        # 更新数据集中的类别名称
        self.dataset.renameClass(row, new_text)
        self.update_classes()
        
        
    def eventFilter(self, obj, event):
        if obj == self.classes_lv and event.type() == QEvent.Leave and self.classes_lv.maximumWidth() > 120:
            # 检查是否有活动的上下文菜单，如果有则不关闭
            active_popup = QApplication.activePopupWidget()
            if active_popup is None:
                self.close_()
        return super().eventFilter(obj, event)
