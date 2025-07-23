from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from APP.Label.utils import generate_distinct_colors

    

    
    
    
class ImageListDelegate(QStyledItemDelegate):
    def __init__(self, dataset, parent=None):
        super().__init__(parent)
        self.hover_row = -1  # 悬停列
        self.dataset = dataset

    def paint(self,painter: QPainter, option, index: QModelIndex | QPersistentModelIndex):
        """绘制列表项"""
        # 只渲染可见项
        if not option.rect.intersects(self.parent().viewport().rect()):
            return
        if not index.isValid():
            return
        
        row = index.row()
        names = self.dataset.data["names"]
        colors = generate_distinct_colors(len(names))
        painter.save()

        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor(26, 72, 95, 180)) #选中状态
        elif option.state & QStyle.StateFlag.State_MouseOver:
            painter.fillRect(option.rect, QColor(70, 130, 180, 100))  #悬停状态
            self.hover_row = index.row()  # 使用正确的属性名
        
        if row == len(names):
            font = painter.font()
            font.setPointSize(20)
            painter.setFont(font)
            painter.setPen(QColor(0, 255, 157))
            painter.drawText(option.rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, "⊕")
        else:
            color_rect = Qt.Rectangle(
                option.rect.x() + 5,
                option.rect.y() + 5,
                50,
                50,
            )
            painter.fillRect(color_rect, QColor(**colors[row]))

            #绘制种类名
            font = painter.font()
            font.setPointSize(15)
            painter.setFont(font)
            text_rect = QRect(
                option.rect.x() + 60,
                option.rect.y(),
                option.rect.width(),
                option.rect.height()
            )
            painter.fillRect(text_rect, QColor(26, 72, 95, 150))
            painter.setPen(QColor(0, 255, 157))
            painter.drawText(text_rect, Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignVCenter, names[row])
        
        painter.restore()
    
    def sizeHint(self, option, index):
        return QSize(max(150, self.parent().width()), 60)  # 返回缩略图大小
    

class ClassesView(QObject):
    """处理img_label和classes_lv的交互逻辑"""
    def __init__(self, classes_lv:QListView):
        super().__init__()
        self.img_label = None
        self.classes_lv = classes_lv
        self.eventConnect()

    def eventConnect(self):
        self.classes_lv.installEventFilter(self)
        self.classes_lv.clicked.connect(self.selectedClass)
    
    def setImgLabel(self, img_label):
        self.img_label = img_label
        self.img_label.Show_Classes_Signal.connect(self.show)
    
    def show(self):
        if self.img_label is None:
            return
        if self.img_label.label:
            model = self.classes_lv.model()
            ns = len(self.img_label.label["names"])
            for i in range(ns):
                model.appendRow(QStandardItem(""))
            
            # 获取第三行的模型索引 
            index = model.index(self.img_label.cls,  0)
            # 设置选中并滚动到可视区域 
            self.classes_lv.setCurrentIndex(index) 
            self.classes_lv.scrollTo(index,  QListView.ScrollHint.PositionAtCenter)
        if self.classes_lv.maximumWidth() == 150:
            self.close_()
        elif 0 < self.classes_lv.maximumWidth() < 120:
            return
        else:
            animal = QPropertyAnimation(self.classes_lv, b"maximumWidth", self.classes_lv.parent())
            animal.setStartValue(self.classes_lv.maximumWidth())
            animal.setEndValue(150)
            animal.setDuration(500)   # 动画时长300ms
            animal.setEasingCurve(QEasingCurve.Type.OutCirc)
            animal.start()
        
    
    def close_(self):
        animal = QPropertyAnimation(self.classes_lv, b"maximumWidth", self.classes_lv.parent())
        animal.setStartValue(self.classes_lv.maximumWidth())
        animal.setEndValue(0)
        animal.setDuration(200)   # 动画时长300ms
        animal.start()
        

    def selectedClass(self, index:QModelIndex):
        self.img_label.cls = index.row()

    def eventFilter(self, obj, event):
        if obj == self.classes_lv  and event.type()  == QEvent.Leave and self.classes_lv.maximumWidth() > 120:
            self.close_()
        return super().eventFilter(obj, event)
    


