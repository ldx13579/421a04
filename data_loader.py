import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from config import Config

class DataLoader:
    def __init__(self, config=None):
        self.config = config if config else Config()
        self.image_size = self.config.IMAGE_SIZE
        self.num_channels = self.config.NUM_CHANNELS
    
    def load_image(self, image_path):
        try:
            img = Image.open(image_path)
            if self.num_channels == 3:
                img = img.convert('RGB')
            else:
                img = img.convert('L')
            return img
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            return None
    
    def resize_image(self, img, target_size=None):
        if target_size is None:
            target_size = self.image_size
        return img.resize(target_size, Image.BILINEAR)
    
    def normalize_image(self, img_array):
        return img_array.astype(np.float32) / 255.0
    
    def preprocess_image(self, img):
        img_resized = self.resize_image(img)
        img_array = np.array(img_resized)
        
        if self.num_channels == 1 and len(img_array.shape) == 2:
            img_array = np.expand_dims(img_array, axis=-1)
        
        img_normalized = self.normalize_image(img_array)
        return img_normalized
    
    def load_dataset_from_directory(self, data_dir=None):
        if data_dir is None:
            data_dir = self.config.RAW_DATA_DIR
        
        if not os.path.exists(data_dir):
            print(f"Data directory {data_dir} does not exist.")
            return None, None, None
        
        class_names = []
        images = []
        labels = []
        
        for class_idx, class_name in enumerate(sorted(os.listdir(data_dir))):
            class_path = os.path.join(data_dir, class_name)
            if os.path.isdir(class_path):
                class_names.append(class_name)
                print(f"Loading class {class_name}...")
                
                for image_name in os.listdir(class_path):
                    if image_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.ppm')):
                        image_path = os.path.join(class_path, image_name)
                        img = self.load_image(image_path)
                        if img is not None:
                            processed_img = self.preprocess_image(img)
                            images.append(processed_img)
                            labels.append(class_idx)
        
        if not images:
            print("No images found in the dataset.")
            return None, None, None
        
        images = np.array(images)
        labels = np.array(labels)
        
        print(f"Loaded {len(images)} images from {len(class_names)} classes.")
        return images, labels, class_names
    
    def split_dataset(self, images, labels, train_ratio=None, val_ratio=None, test_ratio=None):
        if train_ratio is None:
            train_ratio = self.config.TRAIN_RATIO
        if val_ratio is None:
            val_ratio = self.config.VAL_RATIO
        if test_ratio is None:
            test_ratio = self.config.TEST_RATIO
        
        total = train_ratio + val_ratio + test_ratio
        if abs(total - 1.0) > 0.0001:
            raise ValueError(f"Sum of ratios should be 1.0, got {total}")
        
        np.random.seed(self.config.RANDOM_SEED)
        
        if test_ratio > 0:
            X_train_val, X_test, y_train_val, y_test = train_test_split(
                images, labels, test_size=test_ratio, random_state=self.config.RANDOM_SEED, stratify=labels
            )
        else:
            X_train_val, X_test, y_train_val, y_test = images, None, labels, None
        
        if val_ratio > 0:
            val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
            X_train, X_val, y_train, y_val = train_test_split(
                X_train_val, y_train_val, test_size=val_ratio_adjusted, 
                random_state=self.config.RANDOM_SEED, stratify=y_train_val
            )
        else:
            X_train, X_val, y_train, y_val = X_train_val, None, y_train_val, None
        
        dataset = {
            'train': (X_train, y_train),
            'val': (X_val, y_val) if X_val is not None else None,
            'test': (X_test, y_test) if X_test is not None else None
        }
        
        print(f"Dataset split:")
        print(f"  Train: {len(X_train)} samples")
        if X_val is not None:
            print(f"  Validation: {len(X_val)} samples")
        if X_test is not None:
            print(f"  Test: {len(X_test)} samples")
        
        return dataset
    
    def create_one_hot_labels(self, labels, num_classes):
        one_hot = np.zeros((len(labels), num_classes))
        one_hot[np.arange(len(labels)), labels] = 1
        return one_hot
    
    def load_and_prepare_dataset(self, data_dir=None, one_hot=True):
        images, labels, class_names = self.load_dataset_from_directory(data_dir)
        
        if images is None:
            return None, None, None
        
        dataset = self.split_dataset(images, labels)
        
        if one_hot and class_names:
            num_classes = len(class_names)
            for key in dataset:
                if dataset[key] is not None:
                    X, y = dataset[key]
                    dataset[key] = (X, self.create_one_hot_labels(y, num_classes))
        
        return dataset, class_names, images.shape
