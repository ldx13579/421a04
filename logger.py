import logging
import os
import sys
from datetime import datetime
from config import Config

def setup_logger(name=None, log_level=None, log_file=None, console_output=True):
    if name is None:
        name = 'traffic_sign_recognition'
    
    if log_level is None:
        log_level = logging.INFO
    
    logger = logging.getLogger(name)
    logger.setLevel(log_level)
    
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    if console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(log_level)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
    
    if log_file is None:
        try:
            config = Config()
            config.create_dirs()
            logs_dir = os.path.join(config.PROJECT_ROOT, 'logs')
            if not os.path.exists(logs_dir):
                os.makedirs(logs_dir)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = os.path.join(logs_dir, f'{name}_{timestamp}.log')
        except Exception as e:
            print(f"Warning: Could not create log directory: {e}")
            return logger
    
    try:
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        print(f"Warning: Could not create log file: {e}")
    
    return logger

def get_logger(name=None):
    if name is None:
        name = 'traffic_sign_recognition'
    
    logger = logging.getLogger(name)
    
    if not logger.handlers:
        return setup_logger(name)
    
    return logger

class LoggerMixin:
    @property
    def logger(self):
        if not hasattr(self, '_logger') or self._logger is None:
            self._logger = get_logger(self.__class__.__name__)
        return self._logger
