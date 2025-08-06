from PySide6.QtGui import QCursor, QAction,QPixmap
from PySide6.QtCore import Qt, QSize, QRect
from PySide6.QtWidgets import QApplication, QMainWindow, QDialog, QMenu


from APP import APP_ROOT
from APP.Frameless.cursor import CursorDirection
from APP.Frameless.icon import MenuIcon


# main window
class MainWindow(QMainWindow):
    def __init__(self):
        super(MainWindow, self).__init__()
        self.cursor_direction = CursorDirection.Default
        self.left_btn_pressed = False
        self.drag_point = 0
        self.cn_menu = None
        self.en_menu = None
        self.ui = None
    # initialize the window
    def init(self):
        self.init_window()
        self.init_app_bar()
        
    # initialize the window style
    def init_window(self):
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint \
                            | Qt.WindowType.WindowSystemMenuHint | Qt.WindowType.WindowMinimizeButtonHint \
                            | Qt.WindowType.WindowMaximizeButtonHint)
        self.setMouseTracking(True)

    # initialize the window title bar(self-defined logo, title and min/restore/max icons)
    def init_app_bar(self):

        self.ui.Logo_l.setMinimumSize(QSize(24, 24))
        self.ui.Logo_l.setMaximumSize(QSize(24, 24))
        self.ui.Logo_l.setPixmap(QPixmap(APP_ROOT / "APP" / "resources" / "images"/ "logo.png").scaled(QSize(24,24)))
        self.ui.Logo_l.setScaledContents(True)

        self.ui.Max_pb.setVisible(True)
        self.ui.Restore_pb.setVisible(False)

        self.ui.More_pb.setFlat(True)
        self.ui.Min_pb.setFlat(True)
        self.ui.Close_pb.setFlat(True)
        self.ui.Max_pb.setFlat(True)
        self.ui.Restore_pb.setFlat(True)

        self.ui.More_pb.setText("☰")
        self.ui.Min_pb.setText("_")
        self.ui.Close_pb.setText("X")
        self.ui.Max_pb.setText("□")
        self.ui.Restore_pb.setText("⛶")

        # self.ui.More_pb.setIcon(MenuIcon.get_more())
        # self.ui.Min_pb.setIcon(MenuIcon.get_min())
        # self.ui.Close_pb.setIcon(MenuIcon.get_close())
        # self.ui.Max_pb.setIcon(MenuIcon.get_max())
        # self.ui.Restore_pb.setIcon(MenuIcon.get_restore())

        # self.ui.More_pb.setIconSize(QSize(24, 24))
        # self.ui.Min_pb.setIconSize(QSize(24, 24))
        # self.ui.Close_pb.setIconSize(QSize(24, 24))
        # self.ui.Max_pb.setIconSize(QSize(24, 24))
        # self.ui.Restore_pb.setIconSize(QSize(24, 24))


        self.ui.Min_pb.clicked.connect(self.on_min)
        self.ui.Close_pb.clicked.connect(self.on_exit)
        self.ui.Max_pb.clicked.connect(self.on_max)
        self.ui.Restore_pb.clicked.connect(self.on_restore)


    def setTitle(self, title):
        self.ui.Title_l.setText(title)

    # minimize the window
    def on_min(self):
        self.showMinimized()

    # maximize the window
    def on_max(self):
        self.ui.Max_pb.setVisible(False)
        self.ui.Restore_pb.setVisible(True)
        self.showMaximized()

    # restore the window
    def on_restore(self):
        self.ui.Max_pb.setVisible(True)
        self.ui.Restore_pb.setVisible(False)
        self.showNormal()

    # exit the application
    def on_exit(self):
        one = QApplication.instance()
        one.quit()



    # get the cursor direction when dragging the mouse
    def get_cursor_direction(self, global_point):
        padding = 3

        rect = self.rect()
        top_left = self.mapToGlobal(rect.topLeft())
        bottom_right = self.mapToGlobal(rect.bottomRight())

        x = global_point.x()
        y = global_point.y()

        if top_left.x() + padding >= x >= top_left.x() and top_left.y() + padding >= y >= top_left.y():
            self.cursor_direction = CursorDirection.LeftTop
            self.setCursor(QCursor(Qt.SizeFDiagCursor))
        elif bottom_right.x() - padding <= x <= bottom_right.x() and bottom_right.y() - padding <= y <= bottom_right.y():
            self.cursor_direction = CursorDirection.RightBottom
            self.setCursor(QCursor(Qt.SizeFDiagCursor))
        elif top_left.x() + padding >= x >= top_left.x() and bottom_right.y() - padding <= y <= bottom_right.y():
            self.cursor_direction = CursorDirection.LeftBottom
            self.setCursor(QCursor(Qt.SizeBDiagCursor))
        elif bottom_right.x() >= x >= bottom_right.x() - padding and top_left.y() <= y <= top_left.y() + padding:
            self.cursor_direction = CursorDirection.RightTop
            self.setCursor(QCursor(Qt.SizeBDiagCursor))
        elif top_left.x() + padding >= x >= top_left.x():
            self.cursor_direction = CursorDirection.Left
            self.setCursor(QCursor(Qt.SizeHorCursor))
        elif bottom_right.x() >= x >= bottom_right.x() - padding:
            self.cursor_direction = CursorDirection.Right
            self.setCursor(QCursor(Qt.SizeHorCursor))
        elif top_left.y() <= y <= top_left.y() + padding:
            self.cursor_direction = CursorDirection.Up
            self.setCursor(QCursor(Qt.SizeVerCursor))
        elif bottom_right.y() >= y >= bottom_right.y() - padding:
            self.cursor_direction = CursorDirection.Down
            self.setCursor(QCursor(Qt.SizeVerCursor))
        else:
            self.cursor_direction = CursorDirection.Default
            self.setCursor(QCursor(Qt.ArrowCursor))

    # process mouse event when dragging the window
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.left_btn_pressed = True
            if self.cursor_direction != CursorDirection.Default:
                self.mouseGrabber()
            else:
                self.drag_point = e.globalPos() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e):
        global_point = e.globalPos()
        rect = self.rect()
        top_left = self.mapToGlobal(rect.topLeft())
        bottom_right = self.mapToGlobal(rect.bottomRight())

        if not self.left_btn_pressed:
            self.get_cursor_direction(global_point)
        else:
            if self.cursor_direction != CursorDirection.Default:
                move_rect = QRect(top_left, bottom_right)

                if self.cursor_direction == CursorDirection.Left:
                    if bottom_right.x() - global_point.x() <= self.minimumWidth():
                        move_rect.setX(top_left.x())
                    else:
                        move_rect.setX(global_point.x())
                elif self.cursor_direction == CursorDirection.Right:
                    move_rect.setWidth(global_point.x() - top_left.x())
                elif self.cursor_direction == CursorDirection.Up:
                    if bottom_right.y() - global_point.y() <= self.minimumHeight():
                        move_rect.setY(top_left.y())
                    else:
                        move_rect.setY(global_point.y())
                elif self.cursor_direction == CursorDirection.Down:
                    move_rect.setHeight(global_point.y() - top_left.y())
                elif self.cursor_direction == CursorDirection.LeftTop:
                    if bottom_right.x() - global_point.x() <= self.minimumWidth():
                        move_rect.setX(top_left.x())
                    else:
                        move_rect.setX(global_point.x())

                    if bottom_right.y() - global_point.y() <= self.minimumHeight():
                        move_rect.setY(top_left.y())
                    else:
                        move_rect.setY(global_point.y())
                elif self.cursor_direction == CursorDirection.RightTop:
                    move_rect.setWidth(global_point.x() - top_left.x())
                    move_rect.setY(global_point.y())
                elif self.cursor_direction == CursorDirection.LeftBottom:
                    move_rect.setX(global_point.x())
                    move_rect.setHeight(global_point.y() - top_left.y())
                elif self.cursor_direction == CursorDirection.RightBottom:
                    move_rect.setWidth(global_point.x() - top_left.x())
                    move_rect.setHeight(global_point.y() - top_left.y())
                else:
                    pass

                self.setGeometry(move_rect)
            else:
                self.move(e.globalPos() - self.drag_point)
                e.accept()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.left_btn_pressed = False

            if self.cursor_direction != CursorDirection.Default:
                self.releaseMouse()
                self.setCursor(QCursor(Qt.ArrowCursor))
