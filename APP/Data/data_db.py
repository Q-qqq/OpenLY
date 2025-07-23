from PySide6.QtCore import QObject

import sqlite3
from pathlib import Path
from ultralytics.utils import LOGGER



class ImageDataDB(QObject):
    def __init__(self):
        self.db_path = ""
    
    def set_db_path(self, db_path):
        """
        设置数据库路径
        
        参数:
            db_path (str): 数据库文件的完整路径
        """
        self.db_path = db_path
        self.init_db()

    def init_db(self):
        """
            初始化图像数据库表结构
        
        功能说明:
            1. 创建主表 `IMAGES`，用于存储图像元数据：
            - 主键ID (自增)
            - 图像路径 (唯一不可空)
            - 缩略图路径 (唯一不可空)
            - 文件名 (不可空)
            - 图像宽高尺寸
            - 最后修改时间/扫描时间
            - 分类标签 (默认'no_label')
            - 训练/验证标识
            
            2. 创建查询优化索引：
            - 图像路径索引
            - 文件名索引
            - 扫描时间索引  
            - 分类标签索引
            - 训练验证标识索引

        注意事项:
            1. 使用 `IF NOT EXISTS` 确保不会重复创建表/索引
            2. 所有字段都有明确的NOT NULL约束
            3. 路径字段设置UNIQUE约束避免重复存储
            4. 分类标签默认值为'no_label'
        """
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        # 主表
        c.execute('''CREATE TABLE IF NOT EXISTS IMAGES(
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  image_path TEXT UNIQUE NOT NULL,
                  thumbnail_path TEXT UNIQUE NOT NULL, 
                  filename TEXT UNIQUE NOT NULL,
                  last_modified REAL,
                  width INTEGER,
                  height INTEGER,
                  categories TEXT DEFAULT 'no_label',
                  train_val TEXT,
                  tags TEXT,
                  added_date REAL,
                  pred_label TEXT,
                  confusion_matrix TEXT
                  )''')
        # 索引
        c.execute("CREATE INDEX IF NOT EXISTS idx_image_path ON images (image_path)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_filename ON images (filename)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_categories ON images (categories)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_train_val ON images (train_val)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_tags ON images (tags)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_added_date ON images (added_date)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_confution_matrix ON images (confusion_matrix)")
        conn.commit()
        conn.close()

    def addImage(self, 
                image_path,
                thumbnail_path,
                filename, 
                width, 
                height, 
                last_modified, 
                categories, 
                train_val, 
                tags, 
                added_date, 
                pred_label,
                confusion_matrix):
            """
            向数据库中添加或更新图像记录
            
            参数:
                image_path (str): 原始图像文件的完整路径
                thumbnail_path (str): 缩略图文件的完整路径
                width (int): 图像的宽度(像素)
                height (int): 图像的高度(像素)
                last_modified (str): 图像最后修改时间
                last_scanned (str): 图像最后扫描时间
                categories (str): 图像分类类别
                train_val (str): 标识图像用于训练还是验证
            
            返回值:
                int: 返回图像的数据库ID
                
            功能说明:
                1. 如果图像不存在则插入新记录
                2. 如果图像已存在则更新现有记录
            """
            image_path = str(Path(image_path))
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            # 尝试插入新记录
            try:
                c.execute('''INSERT INTO IMAGES
                          (image_path, thumbnail_path, filename, width, height, last_modified, categories, train_val, tags, added_date, pred_label, confusion_matrix)
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                          (image_path, thumbnail_path, filename, width, height, last_modified, categories, train_val, tags, added_date, pred_label, confusion_matrix))
                image_id = c.lastrowid
                conn.commit()
                return image_id
                
            # 处理图像已存在的情况
            except sqlite3.IntegrityError:
                # 更新现有记录的所有字段
                c.execute('''UPDATE images
                          SET image_path = ?, thumbnail_path = ?, filename =?, width = ?, height = ?, last_modified = ?, categories = ?, train_val = ?, tags = ?, added_date = ?, pred_label = ?, confusion_matrix = ?
                          WHERE image_path = ?''',
                          (image_path, thumbnail_path, filename, width, height, last_modified, categories, train_val,  tags, added_date, pred_label, confusion_matrix, image_path))
                conn.commit()
                
                # 查询并返回现有记录的ID
                c.execute('SELECT id FROM images WHERE image_path = ?', (image_path,))
                return c.fetchone()[0]

    def changeImage(self, 
                    det_image_path, 
                    image_path, 
                    thumbnail_path, 
                    filename, 
                    width,
                    height, 
                    last_modified, 
                    categories, 
                    train_val, 
                    tags, 
                    added_date,
                    pred_label,
                    confusion_matrix):
        """
        向数据库中添加或更新图像记录

            参数:
                image_path (str): 原始图像文件的完整路径
                thumbnail_path (str): 缩略图文件的完整路径
                width (int): 图像的宽度(像素)
                height (int): 图像的高度(像素)
                last_modified (str): 图像最后修改时间
                last_scanned (str): 图像最后扫描时间
                categories (str): 图像分类类别
                train_val (str): 标识图像用于训练还是验证
            
            返回值:
                int: 返回图像的数据库ID
                
            功能说明:
                1. 如果图像不存在则插入新记录
                2. 如果图像已存在则更新现有记录
        """
        det_image_path = str(Path(det_image_path))
        image_path = str(Path(image_path))

        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        try:
            # 检查记录是否存在
            c.execute('SELECT id FROM images WHERE image_path = ?', (det_image_path,))
            result = c.fetchone()
            
            if result:
                # 更新现有记录的所有字段
                c.execute('''UPDATE images
                          SET image_path = ?, thumbnail_path = ?, filename = ?, width = ?, height = ?, last_modified = ?, categories = ?, train_val = ?, tags = ?, added_date = ?,  pred_label = ?, confusion_matrix = ?
                          WHERE image_path = ?''',
                          (image_path, thumbnail_path, filename, width, height, last_modified, categories, train_val, tags, added_date, pred_label, confusion_matrix, det_image_path))
                conn.commit()
                
                # 查询并返回现有记录的ID
                c.execute('SELECT id FROM images WHERE image_path = ?', (image_path,))
                return c.fetchone()[0]
            else:
                # 插入新记录
                c.execute('''INSERT INTO images
                          (image_path, thumbnail_path, filename, width, height, last_modified, categories, train_val, tags, added_date, pred_label, confusion_matrix)
                          VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                          (image_path, thumbnail_path, filename, width, height, last_modified, categories, train_val, tags, added_date, pred_label, confusion_matrix))
                conn.commit()
                return c.lastrowid
        except Exception as e:
            LOGGER.error(f"更新或插入图像记录时发生错误: {e}")
            return None
        finally:
            conn.close()

    
    def deleteImage(self, image_path):
        """
        从数据库中删除指定路径的图像记录

        参数:
            image_path (str): 要删除的图像文件路径

        返回值:
            bool: 删除成功返回 True，失败返回 False
        """
        image_path = str(Path(image_path))
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        try:
            # 删除指定路径的图像记录
            c.execute('DELETE FROM images WHERE image_path = ?', (image_path,))
            conn.commit()
            # 检查是否成功删除
            if c.rowcount > 0:
                return True
            else:
                return False
        except sqlite3.Error as e:
            LOGGER.error(f"删除图像记录时发生错误: {e}")
            return False
        finally:
            conn.close()

    def queryImages(self, conditions="", start_row=0, load_count=10000000000):
        """
        查询图像记录

        参数:
            conditions (str): SQL WHERE 子句的条件部分，默认查询所有记录
        返回值:
            list: 包含所有符合条件的图像记录
        """
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()

        query = f"""
        SELECT id, image_path, thumbnail_path, filename, width, height, last_modified, categories, train_val, tags, added_date, pred_label, confusion_matrix
        FROM images {conditions}
        ORDER BY added_date DESC
        LIMIT {load_count} OFFSET {start_row}
        """

        c.execute(query)
        new_data = []
        for row in c.fetchall():
            new_data.append({
                "id": row[0],
                "image_path": row[1],
                "thumbnail_path": row[2],
                "filename": row[3],
                "width": row[4],
                "height": row[5],
                "last_modified": row[6],
                "categories": row[7],
                "train_val": row[8],
                "tags": row[9],
                "added_date": row[10],
                "pred_label": row[11],
                "confusion_matrix": row[12]
                })
        conn.close()
        return new_data
    
    def queryCount(self, conditions = ""):
        """
        查询图像记录的总数

        参数:
            conditions (str): SQL WHERE 子句的条件部分，默认查询所有记录
        返回值:
            int: 符合条件的图像记录总数
        """
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()

        query = f"SELECT COUNT(*) FROM images {conditions}"
        c.execute(query)
        count = c.fetchone()[0]
        conn.close()
        return count

