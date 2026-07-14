
import shutil
from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *
from APP.Design import startQT_ui

from pathlib import Path
import glob

from ultralytics_old.utils.files import increment_path

from APP  import  APP_SETTINGS, PROJ_SETTINGS, EXPERIMENT_SETTINGS, APP_ROOT
from APP.Utils import getExistDirectory, checkProject
from APP import APP_ROOT
from APP.Frameless import FramelessDialog
from APP.Data.data_db import ImageDataDB
from APP.Make.input_dialogM import InputDialog
from APP.Make.message_dialogM import MessageDialog


# theme window(qt-material library themes)
class Start(FramelessDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.ui = Ui_Start(self)
        self.init_ui()
    
    def showEvent(self, arg__1):
        self.ui.show()
        return super().showEvent(arg__1)

    def closeEvent(self, arg__1):
        self.ui.close()
        return super().closeEvent(arg__1)



class Ui_Start(QObject, startQT_ui.Ui_Dialog):
    Open_Project_Signal = Signal(str)
    Close_Signal = Signal()
    def __init__(self, parent):
        super().__init__(parent)
        self.setupUi(parent)
        self.Proj_splitter.setSizes([self.parent().width()* 0.4, self.parent().width() * 0.6])
        self.start = False
        projects= APP_SETTINGS["projects"]
        self.Projs_lw.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.Projs_lw.customContextMenuRequested.connect(self.show_context_menu)
        self.Projs_lw.addItems([p for p in projects if Path(p).exists()])
        self.eventConnect()

    def eventConnect(self):
        self.Projs_lw.doubleClicked.connect(self.openProject)
        self.Create_proj_pb.clicked.connect(lambda :self.newProject(self.Proj_dir_le.text()))
        self.load_proj.clicked.connect(lambda :self.openExtraProject(self.Proj_dir_le.text()))
        self.Browse_proj_dir_pb.clicked.connect(self.browseNewDir)

    def browseNewDir(self):
        project_p = getExistDirectory(self.parent(),"项目文件夹")
        if project_p != "":
            self.Proj_dir_le.setText(project_p)
            self.Proj_name_le.setText(Path(project_p).name)
    
    def changeProjName(self,text):
        if self.Proj_dir_le.text() == "":
            self.Proj_dir_le.setText(str(APP_ROOT.parent() / text))
        elif text != Path(self.Proj_dir_le.text()).name:
            self.Proj_dir_le.setText(str(Path(self.Proj_dir_le.text()).parent / text))

    def newProject(self, project):
        sub_file = glob.glob(f"{project}\\*")
        if len(sub_file):
            MessageDialog.warning(self.parent(), "警告", f"{project}路径下存在其他文件，请重新选择一个空白的文件夹路径")
            return
        #选择初始任务
        task, ok = InputDialog.get_item(self.parent(), "初始任务", "选择项目任务", ["classify", "detect", "segment", "pose", "obb"], 0, False)
        if not ok:
            return
        Path(project).mkdir(parents=True, exist_ok=True)
        APP_SETTINGS.addProject(project)  # 添加新项目至系统列表
        PROJ_SETTINGS.load(project)
        PROJ_SETTINGS["init_task"] = task
        PROJ_SETTINGS.save()

        self.addProject(project)
        self.start = True
        self.Open_Project_Signal.emit(project)
        
    def openProject(self, index):
        item = self.Projs_lw.item(index.row())
        proj = item.text()
        if not checkProject(proj):
            ans = MessageDialog.information(self.parent(), "提示", f"{proj}不是一个完整的项目，请问是否将其删除？",
                                          QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No)
            if ans is QDialogButtonBox.StandardButton.Yes:
                self.delectProject(index)
            return
        self.start = True
        self.Open_Project_Signal.emit(proj)  # 打开项目
    
    def openExtraProject(self, project):
        """打开不在列表中的项目"""
        if not Path(project).exists():
            MessageDialog.warning(self.parent(), "警告", f"{project}路径不存在，请重新选择一个项目路径")
            return
        if not checkProject(project):
            MessageDialog.warning(self.parent(), "警告", f"{project}不是一个完整的项目，请重新选择一个项目路径")
            return
        APP_SETTINGS.addProject(project)
        self.addProject(project)
        self.start = True
        self.Open_Project_Signal.emit(project)
        
    def addProject(self, project):
        items = [Path(self.Projs_lw.item(i).text()) for i in range(self.Projs_lw.count())]
        items = [str(p) for p in items if p.exists()]
        project = str(Path(project))
        if project in items:
            return
        else:
            self.Projs_lw.addItem(project)
    def delectProject(self, index):
        """从列表中移除项目"""
        proj = index.data(Qt.ItemDataRole.DisplayRole)
        if PROJ_SETTINGS["name"] == proj:
            MessageDialog.information(self.parent(), "提示", f"项目{proj}已被打开，无法删除")
            return
        ans = MessageDialog.information(self.parent(), "提示", f"是否删除项目{index.data(Qt.ItemDataRole.DisplayRole)}? \n该操作将不可恢复",
                                      QDialogButtonBox.StandardButton.Yes | QDialogButtonBox.StandardButton.No)
        if not ans or ans == QDialogButtonBox.StandardButton.No:
            return
        
        if Path(proj).exists():
            shutil.rmtree(proj)
            
        self.Projs_lw.takeItem(index.row())
        APP_SETTINGS.removeProject(proj)

    def show_context_menu(self, pos):
        index = self.Projs_lw.indexAt(pos)
        if not index.isValid():
            return
        menu = QMenu(self.Projs_lw)
        open_action = menu.addAction("打开项目")
        delete_action = menu.addAction("删除项目")
        open_action.triggered.connect(lambda: self.openProject(index))
        delete_action.triggered.connect(lambda: self.delectProject(index))
        menu.exec(self.Projs_lw.mapToGlobal(pos))

    def show(self) -> None:
        self.start = False

    def close(self) -> None:
        if not self.start:
            self.Close_Signal.emit()
        




