import copy
import glob
import shutil


from PySide6.QtCore import *
from PySide6.QtGui import *
from PySide6.QtWidgets import *

from pathlib import Path


from APP  import APP_ROOT, PROJ_SETTINGS, APP_SETTINGS, EXPERIMENT_SETTINGS
from APP.Utils import getExistDirectory, getOpenFileName, getOpenFileNames, loadQssStyleSheet, getExperimentPath,checkProject
from APP.Make import VocToYolo, CocoToYolo, PngToYolo
from ultralytics.data.utils import IMG_FORMATS


class MenuTool(QObject):
    New_Project_Signal = Signal(str)
    Open_Project_Signal = Signal(str)
    Open_Exp_Signal = Signal(str)
    Save_Signal = Signal()
    Save_As_Signal = Signal()

    Load_Dataset_Signal = Signal(str)
    Add_No_Labels_Signal = Signal(list)
    def __init__(self, parent, head_layout):
        """parent: train"""
        super().__init__(parent)
        self.head_layout = head_layout
        self.setUi()
        self.eventConnect()
        if APP_SETTINGS["style"] == "cute":
            self.parent().Style_cute_a.setChecked(True)
    
    def setUi(self):
        #文件
        self.file_menu = QMenu("文件", parent=self.parent())

        self.new_menu = QMenu("新建", parent=self.file_menu)
        self.new_project_a = QAction(text="项目", parent=self.new_menu, toolTip="新建项目")
        self.new_exp_a = QAction(text="实验", parent=self.new_menu, toolTip="新建实验")
        self.new_menu.addActions([self.new_project_a, self.new_exp_a])
        self.file_menu.addMenu(self.new_menu)

        self.open_menu = QMenu("打开", parent=self.file_menu)
        self.open_project_a = QAction(text="项目", parent=self.open_menu, toolTip="打开项目")
        self.open_exp_a = QAction(text="实验", parent=self.open_menu, toolTip="打开实验")
        self.open_menu.addActions([self.open_project_a, self.open_exp_a])
        self.file_menu.addMenu(self.open_menu)

        self.save_a = QAction(text="保存", parent=self.file_menu, toolTip="保存当前实验")
        self.save_as_a = QAction(text="另存为", parent=self.file_menu, toolTip="另存当前实验")
        self.back_start_a = QAction(text="返回开始界面", parent=self.file_menu, toolTip="返回开始界面")
        self.exit_a = QAction(text="退出", parent=self.file_menu, toolTip="退出软件")
        self.file_menu.addActions([self.save_a, self.save_as_a, self.back_start_a, self.exit_a])

        #编辑
        self.edit_menu = QMenu("编辑", parent=self.parent())

        self.dataset_menu = QMenu("数据集", parent=self.edit_menu)
        self.add_no_labels_a = QAction(text="添加", parent=self.dataset_menu, toolTip="添加未标注图像")
        self.load_dataset_a = QAction(text="加载", parent=self.dataset_menu, toolTip="加载已标注数据集")
        self.dataset_menu.addActions([self.add_no_labels_a, self.load_dataset_a])
        self.edit_menu.addMenu(self.dataset_menu)

        self.level_menu = QMenu("熟练度", parent=self.edit_menu)
        self.beginner_a = QAction(text="初学者", parent=self.level_menu, toolTip="初学者", checkable=True, checked=APP_SETTINGS["level"]=="初学者")
        self.skilled_a = QAction(text="熟练", parent=self.level_menu, toolTip="熟练", checkable=True, checked=APP_SETTINGS["level"]=="熟练")
        self.master_a = QAction(text="大师", parent=self.level_menu, toolTip="大师", checkable=True, checked=APP_SETTINGS["level"]=="大师")
        self.level_menu.addActions([self.beginner_a, self.skilled_a, self.master_a])
        self.edit_menu.addMenu(self.level_menu)
        
        self.init_args_a = QAction(text="参数初始化", parent=self.edit_menu, toolTip="参数初始化")
        self.edit_menu.addActions([self.init_args_a])

        #视图
        self.view_menu = QMenu("视图", parent=self.parent())
        self.open_args_a = QAction(text="参数面板", parent=self.view_menu, toolTip="打开参数面板")
        self.open_plot_a = QAction(text="结果绘图面板", parent=self.view_menu, toolTip="打开结果绘图面板")
        self.open_sift_images_a = QAction(text="筛选图像面板", parent=self.view_menu, toolTip="打开筛选图像面板")
        self.open_output_a = QAction(text="输出面板", parent=self.view_menu, toolTip="打开输出面板")
        self.open_train_progress_a = QAction(text="训练进度面板", parent=self.view_menu, toolTip="打开训练进度面板")
        self.view_menu.addActions([self.open_args_a, self.open_plot_a])
        self.view_menu.addSeparator()
        self.view_menu.addActions([self.open_sift_images_a, self.open_output_a, self.open_train_progress_a])

        #工具
        self.tool_menu = QMenu("工具", parent=self.parent())
        self.voc_to_yolo_a = QAction(text="VOC转YOLO", parent=self.tool_menu, toolTip="VOC格式转YOLO格式")
        self.coco_to_yolo_a = QAction(text="COCO转YOLO", parent=self.tool_menu, toolTip="COCO格式转YOLO格式")
        self.png_to_yolo_a = QAction(text="PNG转YOLO", parent=self.tool_menu, toolTip="PNG格式转YOLO格式")
        self.tool_menu.addActions([self.voc_to_yolo_a, self.coco_to_yolo_a, self.png_to_yolo_a])

        #设置
        self.set_menu = QMenu("管理", parent=self.parent())
        self.styles_menu = QMenu("主题", parent=self.set_menu)
        self.style_cute_a = QAction(text="Cute", parent=self.styles_menu, toolTip="Cute主题", checkable=True, checked=APP_SETTINGS["style"]=="cute")
        self.style_technology_a = QAction(text="Technology", parent=self.styles_menu, toolTip="Technology主题", checkable=True, checked=APP_SETTINGS["style"]=="technology")
        self.styles_menu.addActions([self.style_cute_a, self.style_technology_a])
        self.set_menu.addMenu(self.styles_menu)

        menubar = QMenuBar(parent=self.parent())
        menubar.setObjectName("Head_menubar")
        menubar.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)  # 添加尺寸策略设置
        menubar.addMenu(self.file_menu)
        menubar.addMenu(self.edit_menu)
        menubar.addMenu(self.view_menu)
        menubar.addMenu(self.tool_menu)
        menubar.addMenu(self.set_menu)

        self.head_layout.insertWidget(1, menubar)
        # 设置菜单栏最小高度以确保正确显示
        menubar.setMinimumHeight(30)

    def eventConnect(self):
        self.new_project_a.triggered.connect(self.file_newProject)
        self.open_project_a.triggered.connect(self.file_openProject)
        self.new_exp_a.triggered.connect(self.file_newExperiment)
        self.open_exp_a.triggered.connect(self.file_openExperiment)
        self.load_dataset_a.triggered.connect(self.edit_loadDataset)
        self.save_a.triggered.connect(self.file_save)
        self.save_as_a.triggered.connect(self.file_saveAs)
        self.exit_a.triggered.connect(self.file_exit)
        self.back_start_a.triggered.connect(self.file_showStart)
        self.voc_to_yolo_a.triggered.connect(self.tool_vocToYolo)
        self.coco_to_yolo_a.triggered.connect(self.tool_cocoToYolo)
        self.png_to_yolo_a.triggered.connect(self.tool_pngToTolo)
        self.style_cute_a.triggered.connect(lambda: self.set_loadStyle("cute"))
        self.style_technology_a.triggered.connect(lambda: self.set_loadStyle("technology"))
        self.add_no_labels_a.triggered.connect(self.edit_addNolabels)


    def file_showStart(self):
        """显示开始界面"""
        self.parent().ui.start_w.show()

    def file_newProject(self):
        """新建项目"""
        proj = getExistDirectory(self.parent(), "项目文件夹")
        if proj != "":
            self.New_Project_Signal.emit(proj)

    def file_openProject(self):
        """打开项目"""
        proj = getExistDirectory(self.parent(), "项目文件")
        if proj != "":
            self.Open_Project_Signal.emit(proj)

    def file_newExperiment(self):
        """新建实验"""
        name, ok = QInputDialog.getText(self.parent(), "新建实验", "实验名称：", text="")
        if ok and name != "":
            new_experiment = Path(PROJ_SETTINGS["name"]) / "experiments" / name
            if new_experiment.exists():
                QMessageBox.warning(self.parent(), "提示", "实验已存在，请重新命名")
                self.file_newExperiment()
                return
            self.Open_Exp_Signal.emit(name)
        elif ok and name == "":
            QMessageBox.warning(self.parent(), "提示", "实验名称不能为空, 创建失败")

    def file_openExperiment(self):
        """打开实验"""
        experiments = glob.glob(str(Path(PROJ_SETTINGS["name"]) / "experiments" / "*"))
        experiments = [Path(e).name for e in experiments]
        experiments.remove("expcache")
        experiment, ok = QInputDialog.getItem(self.parent(),"选择实验", "实验：",experiments,0,False)
        if ok:
            self.Open_Exp_Signal.emit(experiment)

    def file_save(self):
        """保存实验"""
        self.Save_Signal.emit()
        if Path(getExperimentPath()).parent.name == "expcache":   #实验未命名，存储于缓存区
            QMessageBox.information(self.parent(), "提示", "检测到实验为缓存实验，请另存实验到实验区")
            self.Save_As_Signal.emit()


    def file_saveAs(self):
        """实验另存为"""
        self.Save_As_Signal.emit()

    def file_exit(self):
        """退出"""
        self.parent().on_exit()
    

    def edit_loadDataset(self):
        """加载数据集"""
        data = getExistDirectory(self.parent(), "选择需要添加的数据集文件夹")
        if data != "":
            self.Load_Dataset_Signal.emit(data)
    
    def edit_addNolabels(self):
        """添加图像数据到未标注"""
        files,_ = getOpenFileNames(self.parent(), "选择需要添加的文件", filter=f"Image files (*.{' *.'.join(IMG_FORMATS)})")
        if files:
            self.Add_No_Labels_Signal.emit(files)
            
    def tool_vocToYolo(self):
        vy = VocToYolo(self.parent())
        vy.show()

    def tool_cocoToYolo(self):
        cy = CocoToYolo(self.parent())
        cy.show()

    def tool_pngToTolo(self):
        py = PngToYolo(self.parent())
        py.show()

    def set_loadStyle(self, style):
        """加载主题"""
        APP_SETTINGS.update({"style": style})
        loadQssStyleSheet(self.parent().ui.app)
        if self.style_cute_a.isChecked():
            self.style_technology_a.setChecked(False)
        elif self.style_technology_a.isChecked():
            self.style_cute_a.setChecked(False)


