import os
import logging

class Config:
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
    RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
    LOGS_DIR = os.path.join(PROJECT_ROOT, 'logs')
    
    IMAGE_SIZE = (32, 32)
    NUM_CHANNELS = 3
    
    VALID_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp', '.ppm', '.tiff', '.tif'}
    
    TRAIN_RATIO = 0.7
    VAL_RATIO = 0.15
    TEST_RATIO = 0.15
    
    HIDDEN_LAYERS = [256, 128, 64]
    ACTIVATION = 'relu'
    OUTPUT_ACTIVATION = 'softmax'
    
    LEARNING_RATE = 0.001
    EPOCHS = 100
    BATCH_SIZE = 32
    REGULARIZATION = 0.0001
    DROPOUT_RATE = 0.2
    
    RANDOM_SEED = 42
    
    AUGMENTATION_ENABLED = True
    AUGMENTATION_PARAMS = {
        'rotation_range': 15,
        'width_shift_range': 0.1,
        'height_shift_range': 0.1,
        'zoom_range': 0.2,
        'brightness_range': [0.8, 1.2],
        'horizontal_flip': False
    }
    
    LOG_LEVEL = logging.INFO
    LOG_CONSOLE_OUTPUT = True
    LOG_FILE_ENABLED = True
    
    @classmethod
    def create_dirs(cls):
        dirs_to_create = [
            cls.DATA_DIR, 
            cls.RAW_DATA_DIR, 
            cls.PROCESSED_DATA_DIR, 
            cls.MODELS_DIR, 
            cls.OUTPUT_DIR,
            cls.LOGS_DIR
        ]
        
        for dir_path in dirs_to_create:
            try:
                if not os.path.exists(dir_path):
                    os.makedirs(dir_path)
            except Exception as e:
                print(f"Warning: Could not create directory {dir_path}: {e}")
    
    @classmethod
    def ensure_output_dir(cls, filepath):
        try:
            dir_path = os.path.dirname(filepath)
            if dir_path and not os.path.exists(dir_path):
                os.makedirs(dir_path)
        except Exception as e:
            print(f"Warning: Could not create output directory: {e}")
    
    @classmethod
    def is_valid_image_file(cls, filename):
        ext = os.path.splitext(filename.lower())[1]
        return ext in cls.VALID_IMAGE_EXTENSIONS
