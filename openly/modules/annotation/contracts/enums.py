"""标注模块枚举类型定义。"""

from enum import Enum


class AnnotationMode(Enum):
    """标注工具操作模式枚举。

    控制画布上标注工具的交互行为：
    - DISABLED：禁止任何标注操作
    - EDIT：只能编辑已有标签（hit_test 生效，拖拽/删除可用）
    - CREATE：只能新增标签（hit_test 不生效，点击自动开始新标注）
    """

    DISABLED = 0   # 禁止标注
    EDIT = 1       # 编辑模式
    CREATE = 2     # 新增模式

    def __str__(self) -> str:
        return self.name
