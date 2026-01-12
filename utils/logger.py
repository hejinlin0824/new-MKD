import logging
import os
import sys

def setup_logger(name, log_dir='./logs', log_file='train.log', level=logging.INFO):
    """
    设置 Logger，支持同时输出到控制台和文件。
    """
    # 确保日志目录存在
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # 防止重复添加 handler
    if logger.hasHandlers():
        return logger

    # 格式
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')

    # Stream Handler (控制台)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)
    logger.addHandler(sh)

    # File Handler (文件)
    fh = logging.FileHandler(os.path.join(log_dir, log_file))
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    return logger

if __name__ == "__main__":
    log = setup_logger("TestLogger")
    log.info("This is an info message.")
    log.warning("This is a warning.")