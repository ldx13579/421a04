import logging
import os
import sys
import threading
from datetime import datetime
from config import Config

ROOT_LOGGER_NAME = 'traffic_sign_recognition'
_root_logger_initialized = False
_logger_lock = threading.Lock()

def _has_handler_of_type(logger, handler_type):
    for handler in logger.handlers:
        if isinstance(handler, handler_type):
            return True
    return False

def setup_logger(name=None, log_level=None, log_file=None, console_output=True):
    global _root_logger_initialized
    
    if log_level is None:
        log_level = logging.INFO
    
    with _logger_lock:
        root_logger = logging.getLogger(ROOT_LOGGER_NAME)
        root_logger.setLevel(log_level)
        
        if not _root_logger_initialized:
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            
            if console_output and not _has_handler_of_type(root_logger, logging.StreamHandler):
                console_handler = logging.StreamHandler(sys.stdout)
                console_handler.setLevel(log_level)
                console_handler.setFormatter(formatter)
                root_logger.addHandler(console_handler)
            
            if log_file is None:
                try:
                    config = Config()
                    config.create_dirs()
                    logs_dir = os.path.join(config.PROJECT_ROOT, 'logs')
                    if not os.path.exists(logs_dir):
                        os.makedirs(logs_dir)
                    
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    log_file = os.path.join(logs_dir, f'{ROOT_LOGGER_NAME}_{timestamp}.log')
                except Exception as e:
                    print(f"Warning: Could not create log directory: {e}")
                    _root_logger_initialized = True
                    if name and name != ROOT_LOGGER_NAME:
                        child_logger = logging.getLogger(f'{ROOT_LOGGER_NAME}.{name}')
                        child_logger.setLevel(log_level)
                        child_logger.propagate = True
                        child_logger.handlers = []
                        return child_logger
                    return root_logger
            
            if log_file and not _has_handler_of_type(root_logger, logging.FileHandler):
                try:
                    file_handler = logging.FileHandler(log_file, encoding='utf-8')
                    file_handler.setLevel(log_level)
                    file_handler.setFormatter(formatter)
                    root_logger.addHandler(file_handler)
                except Exception as e:
                    print(f"Warning: Could not create log file: {e}")
            
            _root_logger_initialized = True
        
        if name and name != ROOT_LOGGER_NAME:
            child_logger = logging.getLogger(f'{ROOT_LOGGER_NAME}.{name}')
            child_logger.setLevel(log_level)
            child_logger.propagate = True
            child_logger.handlers = []
            return child_logger
        
        return root_logger

def get_logger(name=None):
    global _root_logger_initialized
    
    with _logger_lock:
        if not _root_logger_initialized:
            root_logger = logging.getLogger(ROOT_LOGGER_NAME)
            if not root_logger.handlers:
                setup_logger()
            else:
                _root_logger_initialized = True
    
    if name is None or name == ROOT_LOGGER_NAME:
        return logging.getLogger(ROOT_LOGGER_NAME)
    
    child_logger = logging.getLogger(f'{ROOT_LOGGER_NAME}.{name}')
    child_logger.propagate = True
    child_logger.handlers = []
    return child_logger

class LoggerMixin:
    @property
    def logger(self):
        if not hasattr(self, '_logger') or self._logger is None:
            self._logger = get_logger(self.__class__.__name__)
        return self._logger
