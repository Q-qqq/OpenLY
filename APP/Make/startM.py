
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from APP.Design import startQT_ui

from pathlib import Path
import glob

from ultralytics.utils.files import increment_path

from APP  import  APP_SETTINGS, PROJ_SETTINGS, EXPERIMENT_SETTINGS, APP_ROOT
from APP.Utils import getExistDirectory, checkProject
from APP import APP_ROOT

# theme window(qt-material library themes)
class Start(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_moving = None
        self.start_point = None
        self.window_point = None

        self.ui = Ui_Start(self)

        self.init_window()
        self.init_menu()

    def init_window(self):
        self.ui.logo_l.setMinimumSize(QSize(24, 24))
        self.ui.logo_l.setMaximumSize(QSize(24, 24))
        self.ui.logo_l.setPixmap(QPixmap(APP_ROOT / "APP" / "resources" / "images"/ "logo.png").scaled(QSize(24,24)))
        self.ui.logo_l.setScaledContents(True)
        self.ui.logo_l.setText('')
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint)

    def init_menu(self):
        self.ui.Close_pb.setText('Χ')
        self.ui.Close_pb.clicked.connect(self.on_exit)


    def on_exit(self):
        self.ui.close()
        self.close()
    
    
    def showEvent(self, event:QShowEvent) -> None:
        self.ui.show()


    # process mouse event when dragging the window
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.is_moving = True
            self.start_point = e.globalPosition().toPoint()
            self.window_point = self.frameGeometry().topLeft()

    def mouseMoveEvent(self, e:QMouseEvent):
        if self.is_moving and e.buttons() == Qt.MouseButton.LeftButton:
            pos = e.globalPosition().toPoint() - self.start_point
            self.move(self.window_point + pos)

    def mouseReleaseEvent(self, e):
        self.is_moving = False

class Ui_Start(QObject, startQT_ui.Ui_Dialog):
    Start_Signal = Signal(str)
    def __init__(self, parent):
        super().__init__(parent)
        self.setupUi(parent)
        self.start = False
        projects= APP_SETTINGS["projects"]
        self.Projs_lw.addItems([p for p in projects if Path(p).exists()])
        self.eventConnect()

    def eventConnect(self):
        self.Projs_lw.doubleClicked.connect(self.projsLwDoubleClicked)
        self.Create_proj_pb.clicked.connect(lambda :self.createProject(self.Proj_dir_le.text()))
        self.Add_proj_pb.clicked.connect(lambda :self.addProject(self.Proj_dir_le.text()))
        self.Browse_proj_dir_pb.clicked.connect(self.browseNewDir)

    def browseNewDir(self):
        project_p = getExistDirectory(self,"项目文件夹")
        if project_p != "":
            self.Proj_dir_le.setText(project_p)
            self.Proj_name_le.setText(Path(project_p).name)
    
    def changeProjName(self,text):
        if self.Proj_dir_le.text() == "":
            self.Proj_dir_le.setText(str(APP_ROOT.parent() / text))
        elif text != Path(self.Proj_dir_le.text()).name:
            self.Proj_dir_le.setText(str(Path(self.Proj_dir_le.text()).parent / text))



    def projsLwDoubleClicked(self, selected_r):
        item = self.Projs_lw.item(selected_r.row())
        proj =item.text()
        if not checkProject(proj):
            ans = QMessageBox.information(self, "提示", f"{proj}不是一个完整的项目，请问是否将其从列表中删移除？",
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
            if ans is QMessageBox.Yes:
                self.delectProject(item)
            return
        self.openProject(proj)

    def addItem(self, project):
        items = [Path(self.Projs_lw.item(i).text()) for i in range(self.Projs_lw.count())]
        items = [str(p) for p in items if p.exists()]
        project = str(Path(project))
        if project in items:
            return
        else:
            self.Projs_lw.addItem(project)


    def createProject(self, project):
        sub_file = glob.glob(f"{project}\\*")
        if len(sub_file):
            QMessageBox.warning(self, "警告", f"{project}路径下存在其他文件，请重新选择一个空白的文件夹路径")
            return
        self.createProject(project)
        self.addItem(project)
        self.openProject(project)

    def addProject(self, project):
        self.openProject(project)

    def createProject(self, project):
        project_path = Path(project)
        task, ok = QInputDialog.getItem(self, "选择任务", "选择项目任务", ["detect","v5detect", "obb","segment", "v5segment", "classify", "keypoint"], 0, False)
        if not ok:
            return
        project_path.mkdir(parents=True, exist_ok=True)
        APP_SETTINGS.updateProject(str(project_path))  # 添加新项目至系统列表
        PROJ_SETTINGS.load(str(project_path))
        PROJ_SETTINGS["task"] = task
        PROJ_SETTINGS.save()

    def openProject(self, project):
        if not checkProject(project):
            return
        project = str(Path(project))
        APP_SETTINGS.updateProject(project)
        PROJ_SETTINGS.load(project)
        experiment = PROJ_SETTINGS["current_experiment"]   #实验名称
        exp_cache_p = f"{project}\\experiments\\expcache"
        experiments = [Path(f).name for f in glob.glob(f"{project}\\experiments\\**", recursive=False)]
        cache_experiments= [Path(f).name for f in glob.glob(f"{project}\\experiments\\expcache\\**")]
        if experiment not in experiments and experiment not in cache_experiments:  # current实验不存在， 新建默认实验
            if not experiments:  #不存在其他实验
                experiment_path = increment_path(f"{exp_cache_p}\\untitled", mkdir=True)
                experiment = ".\\expcache\\" +  Path(experiment_path).name
                EXPERIMENT_SETTINGS.load(experiment)
            else:  #存在其他实验
                experiment = experiments[0]
        no_label_path = Path(project) / "data" / "no_label"
        if not no_label_path.exists():
            no_label_path.mkdir(parents=True, exist_ok=True)
        self.start = True
        self.Start_Signal.emit(experiment)  # 打开项目
        self.parent().close()

    def delectProject(self, item):
        """从列表中移除项目"""
        r  = self.Projs_lw.row(item)
        self.Projs_lw.takeItem(r)
        APP_SETTINGS["projects"].pop(APP_SETTINGS["projects"].index(item.text()))

    def show(self) -> None:
        self.start = False

    def close(self) -> None:
        if not self.start:
            self.parent().parent().close()
        




