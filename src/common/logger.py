"""Logger dùng chung: in ra màn hình và ghi file outputs/logs/<ngày>.log."""
import logging
import os
import time

_configured = False


def get_logger(name="traffic", cfg=None):
    global _configured
    logger = logging.getLogger("traffic")
    if not _configured:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%H:%M:%S")
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        logger.addHandler(console)
        # Ghi thêm ra file nếu config có thư mục log
        logs_dir = None
        if cfg is not None:
            logs_dir = (cfg.get("paths") or {}).get("logs_dir")
        if logs_dir:
            try:
                os.makedirs(logs_dir, exist_ok=True)
                log_file = os.path.join(logs_dir, time.strftime("%Y%m%d") + ".log")
                file_handler = logging.FileHandler(log_file, encoding="utf-8")
                file_handler.setFormatter(fmt)
                logger.addHandler(file_handler)
            except OSError:
                logger.warning("Không ghi được file log vào %s", logs_dir)
        _configured = True
    if name == "traffic":
        return logger
    return logger.getChild(name)
