import os
import numpy as np
from typing import Tuple, List, Optional
import cv2
from PIL import Image
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class DataProcessor:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.image_size = self.config.IMAGE_SIZE
        self.image_channels = self.config.IMAGE_CHANNELS
        self.normalize_min = self.config.NORMALIZE_MIN
        self.normalize_max = self.config.NORMALIZE_MAX
    
    def load_image(self, image_path: str) -> np.ndarray:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        image = cv2.imread(image_path)
        if image is None:
            image = np.array(Image.open(image_path).convert('RGB'))
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        return image
    
    def resize_image(self, image: np.ndarray, target_size: Optional[Tuple[int, int]] = None) -> np.ndarray:
        target_size = target_size or self.image_size
        resized = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        return resized
    
    def normalize_image(self, image: np.ndarray) -> np.ndarray:
        image = image.astype(np.float32)
        normalized = (image - np.min(image)) / (np.max(image) - np.min(image) + 1e-8)
        normalized = normalized * (self.normalize_max - self.normalize_min) + self.normalize_min
        return normalized
    
    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        resized = self.resize_image(image)
        normalized = self.normalize_image(resized)
        return normalized
    
    def load_and_preprocess(self, image_path: str) -> np.ndarray:
        image = self.load_image(image_path)
        preprocessed = self.preprocess_image(image)
        return preprocessed
    
    def load_dataset_from_directory(self, 
                                      directory: str, 
                                      class_mode: str = 'categorical') -> Tuple[np.ndarray, np.ndarray]:
        class_dirs = sorted([d for d in os.listdir(directory) 
                            if os.path.isdir(os.path.join(directory, d))])
        
        images = []
        labels = []
        class_to_idx = {class_name: idx for idx, class_name in enumerate(class_dirs)}
        
        for class_name in class_dirs:
            class_path = os.path.join(directory, class_name)
            class_idx = class_to_idx[class_name]
            
            for filename in os.listdir(class_path):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.ppm')):
                    image_path = os.path.join(class_path, filename)
                    try:
                        preprocessed = self.load_and_preprocess(image_path)
                        images.append(preprocessed)
                        labels.append(class_idx)
                    except Exception as e:
                        print(f"Error processing image {image_path}: {e}")
                        continue
        
        images = np.array(images)
        labels = np.array(labels)
        
        if class_mode == 'categorical':
            num_classes = len(class_dirs)
            labels = self.to_categorical(labels, num_classes)
        
        return images, labels
    
    @staticmethod
    def to_categorical(labels: np.ndarray, num_classes: int) -> np.ndarray:
        one_hot = np.zeros((len(labels), num_classes), dtype=np.float32)
        one_hot[np.arange(len(labels)), labels] = 1.0
        return one_hot
    
    @staticmethod
    def from_categorical(one_hot: np.ndarray) -> np.ndarray:
        return np.argmax(one_hot, axis=1)
    
    def split_dataset(self, 
                      images: np.ndarray, 
                      labels: np.ndarray,
                      train_ratio: Optional[float] = None,
                      valid_ratio: Optional[float] = None,
                      test_ratio: Optional[float] = None,
                      random_state: Optional[int] = None) -> Tuple[Tuple[np.ndarray, np.ndarray], 
                                                                   Tuple[np.ndarray, np.ndarray],
                                                                   Tuple[np.ndarray, np.ndarray]]:
        train_ratio = train_ratio or self.config.TRAIN_RATIO
        valid_ratio = valid_ratio or self.config.VALID_RATIO
        test_ratio = test_ratio or self.config.TEST_RATIO
        random_state = random_state or self.config.RANDOM_STATE
        
        np.random.seed(random_state)
        
        indices = np.arange(len(images))
        np.random.shuffle(indices)
        
        train_end = int(len(images) * train_ratio)
        valid_end = train_end + int(len(images) * valid_ratio)
        
        train_indices = indices[:train_end]
        valid_indices = indices[train_end:valid_end]
        test_indices = indices[valid_end:]
        
        X_train = images[train_indices]
        y_train = labels[train_indices]
        X_valid = images[valid_indices]
        y_valid = labels[valid_indices]
        X_test = images[test_indices]
        y_test = labels[test_indices]
        
        return (X_train, y_train), (X_valid, y_valid), (X_test, y_test)
    
    def save_processed_data(self, 
                            X: np.ndarray, 
                            y: np.ndarray, 
                            filename: str,
                            directory: Optional[str] = None) -> str:
        directory = directory or self.config.PROCESSED_DATA_DIR
        if not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        
        filepath = os.path.join(directory, filename)
        np.savez(filepath, X=X, y=y)
        print(f"Data saved to: {filepath}")
        return filepath
    
    def load_processed_data(self, filepath: str) -> Tuple[np.ndarray, np.ndarray]:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Processed data file not found: {filepath}")
        
        data = np.load(filepath)
        X = data['X']
        y = data['y']
        print(f"Data loaded from: {filepath}")
        return X, y
    
    def prepare_dataset(self, 
                       data_directory: str,
                       save_processed: bool = True) -> Tuple[Tuple[np.ndarray, np.ndarray],
                                                               Tuple[np.ndarray, np.ndarray],
                                                               Tuple[np.ndarray, np.ndarray]]:
        print(f"Loading dataset from: {data_directory}")
        images, labels = self.load_dataset_from_directory(data_directory)
        
        print(f"Total images: {len(images)}")
        print(f"Image shape: {images.shape[1:]}")
        
        (X_train, y_train), (X_valid, y_valid), (X_test, y_test) = self.split_dataset(images, labels)
        
        print(f"\nDataset split:")
        print(f"  Training set: {len(X_train)} samples")
        print(f"  Validation set: {len(X_valid)} samples")
        print(f"  Test set: {len(X_test)} samples")
        
        if save_processed:
            self.save_processed_data(X_train, y_train, 'train_data.npz')
            self.save_processed_data(X_valid, y_valid, 'valid_data.npz')
            self.save_processed_data(X_test, y_test, 'test_data.npz')
        
        return (X_train, y_train), (X_valid, y_valid), (X_test, y_test)
