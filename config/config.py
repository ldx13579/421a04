import os

class Config:
    # 项目根目录
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 数据配置
    DATA_DIR = os.path.join(ROOT_DIR, 'data')
    RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
    PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
    
    # 图像配置
    IMAGE_SIZE = (32, 32)  # 统一图像尺寸
    IMAGE_CHANNELS = 3  # RGB图像
    NORMALIZE_MIN = 0.0
    NORMALIZE_MAX = 1.0
    
    # 数据集划分配置
    TRAIN_RATIO = 0.7
    VALID_RATIO = 0.15
    TEST_RATIO = 0.15
    RANDOM_STATE = 42
    
    # 数据增强配置
    AUGMENTATION_ENABLED = True
    AUGMENTATION_FACTOR = 2  # 每张图像生成的增强图像数量
    ROTATION_RANGE = 15  # 旋转角度范围（度）
    WIDTH_SHIFT_RANGE = 0.1  # 水平平移范围
    HEIGHT_SHIFT_RANGE = 0.1  # 垂直平移范围
    ZOOM_RANGE = 0.1  # 缩放范围
    HORIZONTAL_FLIP = False  # 交通标志通常不需要水平翻转
    
    # 神经网络配置
    INPUT_SIZE = IMAGE_SIZE[0] * IMAGE_SIZE[1] * IMAGE_CHANNELS
    HIDDEN_LAYERS = [256, 128, 64]  # 隐藏层神经元数量
    OUTPUT_SIZE = 43  # GTSRB数据集有43类交通标志
    ACTIVATION_FUNCTION = 'relu'  # 隐藏层激活函数
    OUTPUT_ACTIVATION = 'softmax'  # 输出层激活函数
    
    # 训练配置
    LEARNING_RATE = 0.001
    EPOCHS = 100
    BATCH_SIZE = 32
    OPTIMIZER = 'adam'
    LOSS_FUNCTION = 'categorical_crossentropy'
    VALIDATION_SPLIT = 0.1
    EARLY_STOPPING_PATIENCE = 10
    LEARNING_RATE_DECAY = 0.95
    DECAY_STEPS = 1000
    
    # 模型保存配置
    MODEL_DIR = os.path.join(ROOT_DIR, 'models')
    BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.npz')
    CHECKPOINT_DIR = os.path.join(MODEL_DIR, 'checkpoints')
    
    # Web界面配置
    WEB_HOST = '127.0.0.1'
    WEB_PORT = 5000
    WEB_DEBUG = True
    
    # 可视化配置
    VISUALIZATION_ENABLED = True
    PLOT_HISTORY = True
    SAVE_PLOTS = True
    PLOTS_DIR = os.path.join(ROOT_DIR, 'static', 'plots')
    
    @staticmethod
    def ensure_directories():
        directories = [
            Config.DATA_DIR,
            Config.RAW_DATA_DIR,
            Config.PROCESSED_DATA_DIR,
            Config.MODEL_DIR,
            Config.CHECKPOINT_DIR,
            Config.PLOTS_DIR
        ]
        for directory in directories:
            if not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
