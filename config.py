import os

class Config:
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    
    DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
    RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'output')
    
    IMAGE_SIZE = (32, 32)
    NUM_CHANNELS = 3
    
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
    
    @classmethod
    def create_dirs(cls):
        for dir_path in [cls.DATA_DIR, cls.RAW_DATA_DIR, cls.PROCESSED_DATA_DIR, 
                        cls.MODELS_DIR, cls.OUTPUT_DIR]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
