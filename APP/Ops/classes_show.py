from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP.Label.utils import generate_distinct_colors
from APP.Data.datasets import Dataset

    

    
    
    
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

        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor(26, 72, 95, 180)) #选中状态
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor(70, 130, 180, 100))  #悬停状态
            self.hover_row = index.row()  # 使用正确的属性名
        
        if row == len(self.names):
            font = painter.font()
            font.setPointSize(20)
            painter.setFont(font)
            painter.setPen(QColor(0, 255, 157))
            painter.drawText(option.rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, "⊕")
        else:
            font = painter.font()
            font.setPointSize(12)
            painter.setFont(font)
            color_rect = QRect(
                option.rect.x() + 5,
                option.rect.y() + 5,
                40,
                option.rect.height() - 10,
            )
            painter.fillRect(color_rect, QColor(*self.colors[row]))
            painter.drawText(color_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, str(row))

            #绘制种类名
            text_rect = QRect(
                option.rect.x() + 50,
                option.rect.y(),
                option.rect.width() - 50,
                option.rect.height()
            )
            painter.fillRect(text_rect, QColor(26, 72, 95, 150))
            painter.setPen(QColor(0, 255, 157))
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
        editor.setStyleSheet("""
            QLineEdit {
                background-color: rgba(26, 72, 95, 150);
                color: rgb(0, 255, 157);
                border: 1px solid gray;
                border-radius: 4px;
                padding: 2px;
                font-size: 15px;
            }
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
    def __init__(self, parent, dataset:Dataset, classes_lv:QListView):
        super().__init__(parent)
        self.dataset = dataset
        self.classes_lv = classes_lv
        self.model = QStandardItemModel()
        self.classes_lv.setModel(self.model)
         # 添加上下文菜单策略设置
        self.classes_lv.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.classes_lv.customContextMenuRequested.connect(self.show_context_menu)
        self.classes_lv.setMaximumWidth(0)
        self.classes_lv.horizontalScrollBar().hide()
        
        # 启用双击编辑
        self.classes_lv.setEditTriggers(QAbstractItemView.EditTrigger.DoubleClicked | 
                                       QAbstractItemView.EditTrigger.EditKeyPressed)
        
        # 保存动画对象，防止被销毁
        self.open_animation = None
        self.close_animation = None

        self.eventConnect()
    
    def init_project(self):
        self.delegate = ClassStyleDelegate(list(self.dataset.data["names"].values()), self.classes_lv)
        self.classes_lv.setItemDelegate(self.delegate)
        # 连接编辑完成信号
        self.delegate.editingFinished.connect(self.onEditingFinished)
        ns = len(self.dataset.data["names"])
        for i in range(ns+1):  #最后一项 + 用于添加种类
            self.model.appendRow(QStandardItem(""))

    def eventConnect(self):
        self.classes_lv.installEventFilter(self)
        self.classes_lv.clicked.connect(self.addSelected)
    
    def show(self, cls):
        # 获取模型索引 
        index = self.model.index(cls,  0)
        if not index.isValid():
            return
        # 设置选中并滚动到可视区域 
        self.classes_lv.setCurrentIndex(index)
        self.classes_lv.scrollTo(index,  QListView.ScrollHint.PositionAtCenter)
        if self.classes_lv.width() == 170:
            self.close_()
        elif 0 < self.classes_lv.width() < 150:
            return
        else:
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

    def addClass(self):
        name, ok = QInputDialog.getText(self.parent(), "新增种类", "新种类名称：", text="")
        if ok and name != "":
            self.dataset.addClass(name)
            self.model.appendRow(QStandardItem(""))
            self.delegate.setNames(list(self.dataset.data["names"].values()))
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空, 新增种类失败")
    
    def renameClasses(self):
        cls = self.classes_lv.currentIndex().row()
        name, ok = QInputDialog.getText(self.parent(), "重命名种类", "种类新名称：", text="")
        if ok and name != "":
            self.dataset.renameClass(cls, name)
            self.delegate.setNames(list(self.dataset.data["names"].values()))
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空, 重命名种类失败")

    def deleteClass(self):
        cls = self.classes_lv.currentIndex().row()
        self.dataset.deleteClass(cls)
        self.model.removeRow(cls)
        self.delegate.setNames(list(self.dataset.data["names"].values()))
    
    def upInsertClass(self):
        """向上插入"""
        name, ok = QInputDialog.getText(self.parent(), "向上插入新种类", "新种类名称：", text="")
        if ok and name != "":
            cls = self.classes_lv.currentIndex().row()
            self.dataset.insertClass(cls,name)
            self.model.appendRow(QStandardItem(""))
            self.delegate.setNames(list(self.dataset.data["names"].values()))
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空, 新增种类失败")
        
    def downInsertClass(self):
        name, ok = QInputDialog.getText(self.parent(), "向下插入新种类", "新种类名称：", text="")
        if ok and name != "":
            cls = self.classes_lv.currentIndex().row()
            self.dataset.insertClass(cls+1,name)
            self.model.appendRow(QStandardItem(""))
            self.delegate.setNames(list(self.dataset.data["names"].values()))
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空, 新增种类失败")

    def changeClass(self):
        cls = self.classes_lv.currentIndex().row()
        data = self.dataset.data
        names = list(data["names"].values())
        names.remove(data["names"][cls])
        name, ok = QInputDialog.getItem(self.parent(), "修改种类位置", "新位置：", names, 0, False)
        if ok and name != "":
            clsed = list(data["names"].values()).index(name)
            self.dataset.changeClass(cls, clsed)
            self.delegate.setNames(list(self.dataset.data["names"].values()))
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空, 新增种类失败")

    def show_context_menu(self, pos):
        menu = QMenu(self.parent())
        up_insert_cls_a = QAction(menu, text = "向上插入")
        down_insert_cls_a = QAction(menu, text = "向下插入")
        change_cls_a = QAction(menu, text = "修改位置")
        delete_cls_a = QAction(menu, text = "删除")

        up_insert_cls_a.triggered.connect(self.renameClasses)
        down_insert_cls_a.triggered.connect(self.downInsertClass)
        change_cls_a.triggered.connect(self.changeClass)
        delete_cls_a.triggered.connect(self.deleteClass)

        if self.dataset.use_classify:
            menu.addActions([delete_cls_a])
        else:
            menu.addActions([up_insert_cls_a, down_insert_cls_a, change_cls_a, delete_cls_a])
        
        menu.exec_(self.classes_lv.mapToGlobal(pos))

    def onEditingFinished(self, row, new_text):
        """处理编辑完成事件"""
        new_text = new_text.strip()
        names = self.dataset.data["names"]
        # 检查行号是否有效
        if row >= len(names):
            return
        
        # 检查文本是否为空
        if not new_text.strip():
            QMessageBox.warning(self.parent(), "提示", "种类名称不能为空")
            return
        
        if new_text in list(names.values()):
            if new_text != names[row]:
                QMessageBox.warning(self.parent(), "提示", "种类名称已存在")
            return
        
        # 更新数据集中的类别名称
        self.dataset.renameClass(row, new_text)
        self.delegate.setNames(list(self.dataset.data["names"].values()))
        
        
    def eventFilter(self, obj, event):
        if obj == self.classes_lv and event.type() == QEvent.Leave and self.classes_lv.maximumWidth() > 120:
            # 检查是否有活动的上下文菜单，如果有则不关闭
            active_popup = QApplication.activePopupWidget()
            if active_popup is None:
                self.close_()
        return super().eventFilter(obj, event)
