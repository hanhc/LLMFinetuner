import sys
from loguru import logger

def setup_logger(log_level="INFO"):
    """
    配置全局日志记录器。
    """
    logger.remove()  # 移除默认的处理器
    logger.add(
        sys.stdout,
        level=log_level.upper(),
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        colorize=True,
    )
    logger.info("Logger setup complete.")
    return logger

# 在模块级别初始化一次，以便在任何地方导入和使用
log = setup_logger()