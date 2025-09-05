from PySide6.QtCore import (
    Qt, QPropertyAnimation, QEasingCurve, QPoint, QEvent, QTimer
)
from PySide6.QtWidgets import (
    QListView, QScrollBar
)
from PySide6.QtGui import QWheelEvent


class SmoothListView(QListView):
    """
    自定义QListView，支持平滑滚动效果
    默认只支持水平滚动，禁用垂直滚动
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        # 设置为水平布局模式
        self.setFlow(QListView.Flow.LeftToRight)
        self.setWrapping(False)
        
        # 禁用垂直滚动条，只保留水平滚动条
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        
        self.setHorizontalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        
        # 创建水平滚动动画
        self.horizontal_animation = QPropertyAnimation()
        
        # 设置动画属性
        self.horizontal_animation.setTargetObject(self.horizontalScrollBar())
        self.horizontal_animation.setPropertyName(b"value")
        self.horizontal_animation.setEasingCurve(QEasingCurve.OutCubic)
        self.horizontal_animation.setDuration(200)  # 200ms动画时间
        
        # 设置默认的滚动步长
        self.horizontal_step = 20
        
        # 安装事件过滤器以捕获滚轮事件
        self.viewport().installEventFilter(self)

    def setSmoothScrollStep(self, horizontal_step=None):
        """
        设置平滑滚动的步长
        
        Args:
            horizontal_step (int): 水平滚动步长
        """
        if horizontal_step is not None:
            self.horizontal_step = horizontal_step

    def wheelEvent(self, event: QWheelEvent):
        """
        重写滚轮事件以实现平滑的水平滚动
        """
        # 如果正在动画中，则停止动画
        if self.horizontal_animation.state() == QPropertyAnimation.Running:
            self.horizontal_animation.stop()
            
        # 获取水平滚动条
        h_scrollbar = self.horizontalScrollBar()
        
        # 计算滚动步长
        pixel_delta = event.pixelDelta()
        angle_delta = event.angleDelta()
        
        # 如果有像素级滚动数据
        if not pixel_delta.isNull():
            # 优先使用像素级滚动数据
            scroll_amount = pixel_delta.x() or pixel_delta.y()
        else:
            # 否则使用角度数据
            scroll_amount = angle_delta.x() or angle_delta.y()
            
        # 处理水平滚动
        if scroll_amount != 0:
            current_value = h_scrollbar.value()
            # 根据滚动方向和步长计算目标值
            target_value = current_value - scroll_amount * self.horizontal_step / 120
            target_value = max(h_scrollbar.minimum(), 
                             min(target_value, h_scrollbar.maximum()))
            
            self.horizontal_animation.setStartValue(current_value)
            self.horizontal_animation.setEndValue(int(target_value))
            self.horizontal_animation.start()
                
        # 接受事件，防止传递给父类
        event.accept()

    def scrollToSmooth(self, index, hint=QListView.ScrollHint.EnsureVisible):
        """
        平滑滚动到指定索引
        
        Args:
            index: 要滚动到的模型索引
            hint: 滚动提示
        """
        # 先调用原生方法确保索引可见
        self.scrollTo(index, hint)
        
        # 获取目标位置
        rect = self.visualRect(index)
        content_x = rect.x()
        
        # 如果正在动画中，则停止动画
        if self.horizontal_animation.state() == QPropertyAnimation.Running:
            self.horizontal_animation.stop()
            
        # 获取当前值和目标值
        current_value = self.horizontalScrollBar().value()
        target_value = content_x
        
        # 启动动画
        self.horizontal_animation.setStartValue(current_value)
        self.horizontal_animation.setEndValue(target_value)
        self.horizontal_animation.start()

    def keyPressEvent(self, event):
        """
        重写键盘事件处理方法，使上下箭头键和左右箭头键有相同的行为
        """
        key = event.key()
        if key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
            # 将上下箭头键映射为左右箭头键的行为
            if key == Qt.Key.Key_Up:
                event = type(event)(event.type(), Qt.Key.Key_Left, event.modifiers())
            elif key == Qt.Key.Key_Down:
                event = type(event)(event.type(), Qt.Key.Key_Right, event.modifiers())
        
        # 调用父类的键盘事件处理方法
        super().keyPressEvent(event)
