import threading
import traceback
import datetime
from pathlib import Path

from APP import APP_ROOT,PROJ_SETTINGS



class APPLogger:
    def __init__(self, log_name):
        if not Path(log_name).is_absolute():
            self.log_path = Path(PROJ_SETTINGS["name"]) / "logs" / log_name
        else:
            self.log_path = log_name
        
        
        self.lock = threading.Lock()

    def log_error(self, error_msg, exc_info=None):
        """
        记录错误信息到日志文件
        :param error_msg: 错误描述信息
        :param exc_info: 可选，异常对象（如sys.exc_info()或Exception实例）
        """
        if not self.log_path.parent.exists():
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            with open(self.log_path, "w") as f:
                pass
        now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_lines = [f"[{now}] : {error_msg}\n"]
        if exc_info:
            if isinstance(exc_info, BaseException):
                tb = ''.join(traceback.format_exception(type(exc_info), exc_info, exc_info.__traceback__))
            else:
                tb = ''.join(traceback.format_exception(*exc_info))
            log_lines.append(tb)
        with self.lock:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.writelines(log_lines)

