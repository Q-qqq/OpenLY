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
        # 启用自动清理空间功能
        c.execute("PRAGMA auto_vacuum = FULL")
        # 主表
        c.execute('''CREATE TABLE IF NOT EXISTS IMAGES(
                  id INTEGER PRIMARY KEY AUTOINCREMENT,
                  image_path TEXT UNIQUE NOT NULL,
                  thumbnail_path TEXT UNIQUE NOT NULL, 
                  filename TEXT UNIQUE NOT NULL,
                  last_modified REAL,
                  width INTEGER,
                  height INTEGER,
                  categories TEXT DEFAULT no_label,
                  train_val TEXT,
                  tags TEXT,
                  added_date REAL,
                  pred_label TEXT
                  )''')
        # 索引
        c.execute("CREATE INDEX IF NOT EXISTS idx_image_path ON images (image_path)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_filename ON images (filename)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_categories ON images (categories)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_train_val ON images (train_val)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_tags ON images (tags)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_added_date ON images (added_date)")
        conn.commit()
        conn.close()
    
    def add_experiment_column(self, experiment_name):
        """
        为指定实验添加混淆矩阵列
        
        参数:
            experiment_name (str): 实验名称
            
        返回值:
            bool: 操作成功返回 True，失败返回 False
        """
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        try:
            # 检查列是否已存在
            c.execute("PRAGMA table_info(images)")
            columns = [info[1] for info in c.fetchall()]
            column_name = f"confusion_matrix_{experiment_name}"
            
            if column_name not in columns:
                # 添加新列
                c.execute(f"ALTER TABLE images ADD COLUMN {column_name} TEXT")
                conn.commit()
                
                # 执行VACUUM操作以减小数据库大小
                c.execute("VACUUM")
                
                # 执行完整性检查
                c.execute("PRAGMA integrity_check")
                result = c.fetchone()
                if result[0] != 'ok':
                    LOGGER.warning(f"数据库完整性检查失败: {result[0]}")
                
            return True
        except sqlite3.Error as e:
            LOGGER.error(f"添加实验列时发生错误: {e}")
            return False
        finally:
            conn.close()
    
    def remove_experiment_column(self, experiment_name):
        """
        删除指定实验的混淆矩阵列
        
        参数:
            experiment_name (str): 实验名称
            
        返回值:
            bool: 操作成功返回 True，失败返回 False
        """
        conn = sqlite3.connect(self.db_path)
        try:
            # SQLite不支持直接删除列，需要重建表
            c = conn.cursor()
            
            # 获取当前表结构
            c.execute("PRAGMA table_info(images)")
            columns = c.fetchall()
            
            # 构建新表结构（排除要删除的列）
            column_names = []
            column_defs = []
            column_name_to_remove = f"confusion_matrix_{experiment_name}"
            
            for col in columns:
                col_name = col[1]
                if col_name != column_name_to_remove:
                    column_names.append(col_name)
                    col_def = f"{col_name} {col[2]}"
                    if col[3]:  # not null
                        col_def += " NOT NULL"
                    if col[4] is not None:  # default value
                        if isinstance(col[4], str):
                            col_def += f" DEFAULT '{col[4].replace("'", "''").strip("''")}'"
                        else:
                            col_def += f" DEFAULT {col[4]}"
                    if col[5]:  # primary key
                        col_def += " PRIMARY KEY"
                    column_defs.append(col_def)
            
            # 创建新表
            new_table_def = f"CREATE TABLE images_new ({', '.join(column_defs)})"
            c.execute(new_table_def)
            
            # 复制数据
            c.execute(f"INSERT INTO images_new ({', '.join(column_names)}) SELECT {', '.join(column_names)} FROM images")
            
            # 删除旧表并重命名新表
            c.execute("DROP TABLE images")
            c.execute("ALTER TABLE images_new RENAME TO images")
            
            # 重建索引
            c.execute("CREATE INDEX IF NOT EXISTS idx_image_path ON images (image_path)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_filename ON images (filename)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_categories ON images (categories)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_train_val ON images (train_val)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_tags ON images (tags)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_added_date ON images (added_date)")
            
            conn.commit()
            
            # 执行VACUUM操作以减小数据库大小（必须在事务外执行）
            c.execute("VACUUM")
            
            # 执行完整性检查
            c.execute("PRAGMA integrity_check")
            result = c.fetchone()
            if result[0] != 'ok':
                LOGGER.warning(f"数据库完整性检查失败: {result[0]}")
            
            return True
        except sqlite3.Error as e:
            LOGGER.error(f"删除实验列时发生错误: {e}")
            return False
        finally:
            conn.close()
    
    def update_experiment_column(self, old_experiment_name, new_experiment_name):
        """
        更新实验列名（重命名实验）
        
        参数:
            old_experiment_name (str): 旧实验名称
            new_experiment_name (str): 新实验名称
            
        返回值:
            bool: 操作成功返回 True，失败返回 False
        """
        conn = sqlite3.connect(self.db_path)
        try:
            # SQLite不支持直接重命名列，需要重建表
            c = conn.cursor()
            
            # 获取当前表结构
            c.execute("PRAGMA table_info(images)")
            columns = c.fetchall()
            
            # 构建新表结构（重命名列）
            column_names = []
            column_defs = []
            old_column_name = f"confusion_matrix_{old_experiment_name}"
            new_column_name = f"confusion_matrix_{new_experiment_name}"
            
            for col in columns:
                col_name = col[1]
                if col_name == old_column_name:
                    col_name = new_column_name
                
                column_names.append(col_name)
                col_def = f"{col_name} {col[2]}"
                if col[3]:  # not null
                    col_def += " NOT NULL"
                if col[4] is not None:  # default value
                    if isinstance(col[4], str):
                        col_def += f" DEFAULT '{col[4].replace("'", "''").strip("''")}'"
                    else:
                        col_def += f" DEFAULT {col[4]}"
                if col[5]:  # primary key
                    col_def += " PRIMARY KEY"
                column_defs.append(col_def)
            
            # 创建新表
            new_table_def = f"CREATE TABLE images_new ({', '.join(column_defs)})"
            c.execute(new_table_def)
            
            # 复制数据，重命名列
            old_cols = [col[1] for col in columns]
            c.execute(f"INSERT INTO images_new ({', '.join(column_names)}) SELECT {', '.join(old_cols)} FROM images")
            
            # 删除旧表并重命名新表
            c.execute("DROP TABLE images")
            c.execute("ALTER TABLE images_new RENAME TO images")
            
            # 重建索引
            c.execute("CREATE INDEX IF NOT EXISTS idx_image_path ON images (image_path)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_filename ON images (filename)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_categories ON images (categories)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_train_val ON images (train_val)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_tags ON images (tags)")
            c.execute("CREATE INDEX IF NOT EXISTS idx_added_date ON images (added_date)")
            
            conn.commit()
            
            # 执行VACUUM操作以减小数据库大小（必须在事务外执行）
            c.execute("VACUUM")
            
            # 执行完整性检查
            c.execute("PRAGMA integrity_check")
            result = c.fetchone()
            if result[0] != 'ok':
                LOGGER.warning(f"数据库完整性检查失败: {result[0]}")
            
            conn.commit()
            return True
        except sqlite3.Error as e:
            LOGGER.error(f"更新实验列名时发生错误: {e}")
            return False
        finally:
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
                **kwargs):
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
            confusion_matrices = kwargs
            image_path = str(Path(image_path))
            conn = sqlite3.connect(self.db_path)
            c = conn.cursor()
            
            # 处理混淆矩阵数据
            update_fields = []
            update_values = []
            insert_columns = []
            insert_values = []
            
            # 基本字段
            basic_fields = [
                ("image_path", image_path),
                ("thumbnail_path", thumbnail_path),
                ("filename", filename),
                ("width", width),
                ("height", height),
                ("last_modified", last_modified),
                ("categories", categories),
                ("train_val", train_val),
                ("tags", tags),
                ("added_date", added_date),
                ("pred_label", pred_label)
            ]
            
            for field, value in basic_fields:
                update_fields.append(f"{field} = ?")
                update_values.append(value)
                insert_columns.append(field)
                insert_values.append(value)
            
            # 混淆矩阵字段
            if confusion_matrices:
                for column_name, matrix_data in confusion_matrices.items():
                    update_fields.append(f"{column_name} = ?")
                    update_values.append(matrix_data)
                    insert_columns.append(column_name)
                    insert_values.append(matrix_data)
            
            # 尝试插入新记录
            try:
                insert_query = f'''INSERT INTO IMAGES
                          ({', '.join(insert_columns)})
                          VALUES ({', '.join(['?' for _ in insert_columns])})'''
                c.execute(insert_query, insert_values)
                image_id = c.lastrowid
                conn.commit()
                return image_id
                
            # 处理图像已存在的情况
            except sqlite3.IntegrityError:
                # 更新现有记录的所有字段
                update_query = f'''UPDATE images
                          SET {', '.join(update_fields)}
                          WHERE image_path = ?'''
                c.execute(update_query, update_values + [image_path])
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
                    **kwargs):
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
        confusion_matrices = kwargs
        det_image_path = str(Path(det_image_path))
        image_path = str(Path(image_path))

        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        try:
            # 检查记录是否存在
            c.execute('SELECT id FROM images WHERE image_path = ?', (det_image_path,))
            result = c.fetchone()
            
            # 处理混淆矩阵数据
            update_fields = []
            update_values = []
            
            # 基本字段
            basic_fields = [
                ("image_path", image_path),
                ("thumbnail_path", thumbnail_path),
                ("filename", filename),
                ("width", width),
                ("height", height),
                ("last_modified", last_modified),
                ("categories", categories),
                ("train_val", train_val),
                ("tags", tags),
                ("added_date", added_date),
                ("pred_label", pred_label)
            ]
            
            for field, value in basic_fields:
                update_fields.append(f"{field} = ?")
                update_values.append(value)
            
            # 混淆矩阵字段
            if confusion_matrices:
                for column_name, matrix_data in confusion_matrices.items():
                    update_fields.append(f"{column_name} = ?")
                    update_values.append(matrix_data)
            
            if result:
                # 更新现有记录的所有字段
                update_query = f'''UPDATE images
                          SET {', '.join(update_fields)}
                          WHERE image_path = ?'''
                c.execute(update_query, update_values + [det_image_path])
                conn.commit()
                
                # 查询并返回现有记录的ID
                c.execute('SELECT id FROM images WHERE image_path = ?', (image_path,))
                return c.fetchone()[0]
            else:
                # 插入新记录
                insert_columns = [field for field, _ in basic_fields]
                insert_values = [value for _, value in basic_fields]
                
                # 添加混淆矩阵字段
                if confusion_matrices:
                    for column_name, matrix_data in confusion_matrices.items():
                        insert_columns.append(column_name)
                        insert_values.append(matrix_data)
                
                insert_query = f'''INSERT INTO images
                          ({', '.join(insert_columns)})
                          VALUES ({', '.join(['?' for _ in insert_columns])})'''
                c.execute(insert_query, insert_values)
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

        # 获取表的所有列名
        c.execute("PRAGMA table_info(images)")
        columns_info = c.fetchall()
        column_names = [col[1] for col in columns_info]
        
        query = f"""
        SELECT {', '.join(column_names)}
        FROM images {conditions}
        ORDER BY added_date DESC
        LIMIT {load_count} OFFSET {start_row}
        """

        c.execute(query)
        new_data = []
        for row in c.fetchall():
            row_data = {}
            for i, col_name in enumerate(column_names):
                row_data[col_name] = row[i]
            new_data.append(row_data)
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

    def updateConfusionMatrix(self, image_path, experiment_name, confusion_matrix_data):
        """
        更新特定图像的特定实验混淆矩阵数据

        参数:
            image_path (str): 图像路径
            experiment_name (str): 实验名称
            confusion_matrix_data (str): 混淆矩阵数据

        返回值:
            bool: 更新成功返回 True，失败返回 False
        """
        image_path = str(Path(image_path))
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        try:
            column_name = f"confusion_matrix_{experiment_name}"
            query = f"UPDATE images SET {column_name} = ? WHERE image_path = ?"
            c.execute(query, (confusion_matrix_data, image_path))
            conn.commit()
            return c.rowcount > 0
        except sqlite3.Error as e:
            LOGGER.error(f"更新混淆矩阵数据时发生错误: {e}")
            return False
        finally:
            conn.close()

    def updatePredLabel(self, image_path, pred_label_data):
        """
        更新特定图像的特定实验混淆矩阵数据

        参数:
            image_path (str): 图像路径
            pred_label_data (str): 预测标签 数据

        返回值:
            bool: 更新成功返回 True，失败返回 False
        """
        image_path = str(Path(image_path))
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        try:
            query = f"UPDATE images SET pred_label = ? WHERE image_path = ?"
            c.execute(query, (pred_label_data, image_path))
            conn.commit()
            return c.rowcount > 0
        except sqlite3.Error as e:
            LOGGER.error(f"更新预测标签数据时发生错误: {e}")
            return False
        finally:
            conn.close()

    def updateTag(self, image_path, tag):
        """
        更新特定图像的特定实验混淆矩阵数据

        参数:
            image_path (str): 图像路径
            tag (str): 样本标签

        返回值:
            bool: 更新成功返回 True，失败返回 False
        """
        image_path = str(Path(image_path))
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        try:
            query = f"UPDATE images SET tags = ? WHERE image_path = ?"
            c.execute(query, (tag, image_path))
            conn.commit()
            return c.rowcount > 0
        except sqlite3.Error as e:
            LOGGER.error(f"更新预测标签数据时发生错误: {e}")
            return False
        finally:
            conn.close()

    def copy_experiment_column(self, source_experiment_name, target_experiment_name):
        """
        复制一个实验列的数据到另一个实验列
        
        参数:
            source_experiment_name (str): 源实验名称
            target_experiment_name (str): 目标实验名称
            
        返回值:
            bool: 操作成功返回 True，失败返回 False
        """
        conn = sqlite3.connect(self.db_path)
        try:
            c = conn.cursor()
            
            # 构造列名
            source_column_name = f"confusion_matrix_{source_experiment_name}"
            target_column_name = f"confusion_matrix_{target_experiment_name}"
            
            # 检查源列是否存在
            c.execute("PRAGMA table_info(images)")
            columns = [info[1] for info in c.fetchall()]
            
            if source_column_name not in columns:
                LOGGER.error(f"源列 {source_column_name} 不存在")
                return False
            
            # 如果目标列不存在，则添加目标列
            if target_column_name not in columns:
                c.execute(f"ALTER TABLE images ADD COLUMN {target_column_name} TEXT")
            
            # 执行复制操作
            query = f"UPDATE images SET {target_column_name} = {source_column_name}"
            c.execute(query)
            conn.commit()
            # 执行VACUUM操作以减小数据库大小（必须在事务外执行）
            c.execute("VACUUM")
            
            # 执行完整性检查
            c.execute("PRAGMA integrity_check")
            result = c.fetchone()
            if result[0] != 'ok':
                LOGGER.warning(f"数据库完整性检查失败: {result[0]}")
            
            conn.commit()
            return True
        except sqlite3.Error as e:
            LOGGER.error(f"复制实验列时发生错误: {e}")
            return False
        finally:
            conn.close()
