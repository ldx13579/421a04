import os
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from config import Config
from logger import LoggerMixin

class DataLoader(LoggerMixin):
    def __init__(self, config=None):
        self.config = config if config else Config()
        self.image_size = self.config.IMAGE_SIZE
        self.num_channels = self.config.NUM_CHANNELS
        self.logger.info(f"DataLoader initialized with image size: {self.image_size}, channels: {self.num_channels}")
    
    def _validate_image_path(self, image_path):
        if not os.path.exists(image_path):
            self.logger.error(f"Image path does not exist: {image_path}")
            return False
        
        if not os.path.isfile(image_path):
            self.logger.error(f"Path is not a file: {image_path}")
            return False
        
        if not self.config.is_valid_image_file(image_path):
            self.logger.warning(f"File extension not recognized as image: {image_path}")
            return False
        
        return True
    
    def _is_valid_image_content(self, image_path):
        try:
            with Image.open(image_path) as img:
                img.verify()
            return True
        except Exception as e:
            self.logger.warning(f"Invalid image content: {image_path}, error: {e}")
            return False
    
    def load_image(self, image_path):
        try:
            if not self._validate_image_path(image_path):
                self.logger.debug(f"Skipping invalid image path: {image_path}")
                return None
            
            if not self._is_valid_image_content(image_path):
                self.logger.debug(f"Skipping corrupted image: {image_path}")
                return None
            
            try:
                img = Image.open(image_path)
                
                if self.num_channels == 3:
                    img = img.convert('RGB')
                else:
                    img = img.convert('L')
                
                self.logger.debug(f"Successfully loaded image: {image_path}")
                return img
                
            except Exception as e:
                self.logger.error(f"Error processing image {image_path}: {e}")
                return None
                
        except Exception as e:
            self.logger.error(f"Unexpected error loading image {image_path}: {e}")
            return None
    
    def resize_image(self, img, target_size=None):
        try:
            if target_size is None:
                target_size = self.image_size
            
            if not isinstance(img, Image.Image):
                self.logger.error("Invalid image object for resizing")
                return None
            
            return img.resize(target_size, Image.BILINEAR)
            
        except Exception as e:
            self.logger.error(f"Error resizing image: {e}")
            return None
    
    def normalize_image(self, img_array):
        try:
            if img_array is None:
                self.logger.error("Cannot normalize None image array")
                return None
            
            img_array = np.asarray(img_array)
            if img_array.dtype != np.float32:
                img_array = img_array.astype(np.float32)
            
            normalized = img_array / 255.0
            return normalized
            
        except Exception as e:
            self.logger.error(f"Error normalizing image: {e}")
            return None
    
    def preprocess_image(self, img):
        try:
            if img is None:
                self.logger.error("Cannot preprocess None image")
                return None
            
            img_resized = self.resize_image(img)
            if img_resized is None:
                self.logger.error("Image resizing failed")
                return None
            
            img_array = np.array(img_resized)
            
            if self.num_channels == 1 and len(img_array.shape) == 2:
                img_array = np.expand_dims(img_array, axis=-1)
            elif self.num_channels == 3 and len(img_array.shape) == 2:
                img_array = np.stack([img_array] * 3, axis=-1)
            
            img_normalized = self.normalize_image(img_array)
            if img_normalized is None:
                self.logger.error("Image normalization failed")
                return None
            
            return img_normalized
            
        except Exception as e:
            self.logger.error(f"Error preprocessing image: {e}")
            return None
    
    def load_dataset_from_directory(self, data_dir=None):
        try:
            if data_dir is None:
                data_dir = self.config.RAW_DATA_DIR
            
            if not os.path.exists(data_dir):
                self.logger.error(f"Data directory does not exist: {data_dir}")
                return None, None, None
            
            if not os.path.isdir(data_dir):
                self.logger.error(f"Path is not a directory: {data_dir}")
                return None, None, None
            
            class_names = []
            images = []
            labels = []
            skipped_images = 0
            
            self.logger.info(f"Loading dataset from: {data_dir}")
            
            try:
                dir_items = sorted(os.listdir(data_dir))
            except Exception as e:
                self.logger.error(f"Error listing directory {data_dir}: {e}")
                return None, None, None
            
            for class_idx, class_name in enumerate(dir_items):
                class_path = os.path.join(data_dir, class_name)
                
                try:
                    if not os.path.isdir(class_path):
                        self.logger.debug(f"Skipping non-directory item: {class_path}")
                        continue
                    
                    class_names.append(class_name)
                    self.logger.info(f"Loading class {class_name} (index: {class_idx})")
                    
                    try:
                        image_files = os.listdir(class_path)
                    except Exception as e:
                        self.logger.error(f"Error listing class directory {class_path}: {e}")
                        continue
                    
                    class_image_count = 0
                    for image_name in image_files:
                        try:
                            if not self.config.is_valid_image_file(image_name):
                                self.logger.debug(f"Skipping non-image file: {image_name}")
                                continue
                            
                            image_path = os.path.join(class_path, image_name)
                            
                            img = self.load_image(image_path)
                            if img is None:
                                skipped_images += 1
                                continue
                            
                            processed_img = self.preprocess_image(img)
                            if processed_img is None:
                                skipped_images += 1
                                continue
                            
                            images.append(processed_img)
                            labels.append(class_idx)
                            class_image_count += 1
                            
                        except Exception as e:
                            self.logger.error(f"Error processing image {image_name}: {e}")
                            skipped_images += 1
                            continue
                    
                    self.logger.info(f"Loaded {class_image_count} images from class {class_name}")
                    
                except Exception as e:
                    self.logger.error(f"Error processing class {class_name}: {e}")
                    continue
            
            if not images:
                self.logger.warning("No valid images found in the dataset")
                return None, None, None
            
            try:
                images = np.array(images)
                labels = np.array(labels)
            except Exception as e:
                self.logger.error(f"Error converting to numpy arrays: {e}")
                return None, None, None
            
            self.logger.info(f"Dataset loaded successfully: {len(images)} images from {len(class_names)} classes")
            if skipped_images > 0:
                self.logger.warning(f"Skipped {skipped_images} invalid or corrupted images")
            
            return images, labels, class_names
            
        except Exception as e:
            self.logger.error(f"Unexpected error loading dataset: {e}")
            return None, None, None
    
    def split_dataset(self, images, labels, train_ratio=None, val_ratio=None, test_ratio=None):
        try:
            if train_ratio is None:
                train_ratio = self.config.TRAIN_RATIO
            if val_ratio is None:
                val_ratio = self.config.VAL_RATIO
            if test_ratio is None:
                test_ratio = self.config.TEST_RATIO
            
            if images is None or labels is None:
                self.logger.error("Cannot split None dataset")
                return None
            
            if len(images) != len(labels):
                self.logger.error(f"Images and labels count mismatch: {len(images)} vs {len(labels)}")
                return None
            
            total = train_ratio + val_ratio + test_ratio
            if abs(total - 1.0) > 0.0001:
                self.logger.error(f"Sum of ratios should be 1.0, got {total}")
                raise ValueError(f"Sum of ratios should be 1.0, got {total}")
            
            self.logger.info(f"Splitting dataset with ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")
            
            np.random.seed(self.config.RANDOM_SEED)
            
            X_test, y_test = None, None
            if test_ratio > 0:
                try:
                    X_train_val, X_test, y_train_val, y_test = train_test_split(
                        images, labels, test_size=test_ratio, 
                        random_state=self.config.RANDOM_SEED, stratify=labels
                    )
                    self.logger.info(f"Test set size: {len(X_test)}")
                except Exception as e:
                    self.logger.warning(f"Stratified split failed, using random split: {e}")
                    X_train_val, X_test, y_train_val, y_test = train_test_split(
                        images, labels, test_size=test_ratio, 
                        random_state=self.config.RANDOM_SEED
                    )
            else:
                X_train_val, X_test, y_train_val, y_test = images, None, labels, None
            
            X_val, y_val = None, None
            if val_ratio > 0 and X_train_val is not None:
                try:
                    val_ratio_adjusted = val_ratio / (train_ratio + val_ratio)
                    X_train, X_val, y_train, y_val = train_test_split(
                        X_train_val, y_train_val, test_size=val_ratio_adjusted, 
                        random_state=self.config.RANDOM_SEED, stratify=y_train_val
                    )
                    self.logger.info(f"Validation set size: {len(X_val)}")
                except Exception as e:
                    self.logger.warning(f"Stratified validation split failed, using random split: {e}")
                    X_train, X_val, y_train, y_val = train_test_split(
                        X_train_val, y_train_val, test_size=val_ratio_adjusted, 
                        random_state=self.config.RANDOM_SEED
                    )
            else:
                X_train, X_val, y_train, y_val = X_train_val, None, y_train_val, None
            
            dataset = {
                'train': (X_train, y_train),
                'val': (X_val, y_val) if X_val is not None else None,
                'test': (X_test, y_test) if X_test is not None else None
            }
            
            self.logger.info(f"Dataset split completed:")
            self.logger.info(f"  Train: {len(X_train)} samples")
            if X_val is not None:
                self.logger.info(f"  Validation: {len(X_val)} samples")
            if X_test is not None:
                self.logger.info(f"  Test: {len(X_test)} samples")
            
            return dataset
            
        except Exception as e:
            self.logger.error(f"Error splitting dataset: {e}")
            return None
    
    def create_one_hot_labels(self, labels, num_classes):
        try:
            if labels is None:
                self.logger.error("Cannot create one-hot labels from None")
                return None
            
            if num_classes <= 0:
                self.logger.error(f"Invalid number of classes: {num_classes}")
                return None
            
            labels = np.asarray(labels)
            
            if labels.max() >= num_classes:
                self.logger.warning(f"Label index {labels.max()} exceeds num_classes {num_classes}")
            
            one_hot = np.zeros((len(labels), num_classes))
            one_hot[np.arange(len(labels)), labels] = 1
            
            return one_hot
            
        except Exception as e:
            self.logger.error(f"Error creating one-hot labels: {e}")
            return None
    
    def load_and_prepare_dataset(self, data_dir=None, one_hot=True):
        try:
            self.logger.info("Starting dataset loading and preparation...")
            
            images, labels, class_names = self.load_dataset_from_directory(data_dir)
            
            if images is None:
                self.logger.error("Failed to load dataset")
                return None, None, None
            
            dataset = self.split_dataset(images, labels)
            
            if dataset is None:
                self.logger.error("Failed to split dataset")
                return None, None, None
            
            if one_hot and class_names:
                num_classes = len(class_names)
                self.logger.info(f"Creating one-hot labels for {num_classes} classes")
                
                for key in dataset:
                    if dataset[key] is not None:
                        try:
                            X, y = dataset[key]
                            one_hot_labels = self.create_one_hot_labels(y, num_classes)
                            if one_hot_labels is not None:
                                dataset[key] = (X, one_hot_labels)
                        except Exception as e:
                            self.logger.error(f"Error converting {key} labels to one-hot: {e}")
            
            self.logger.info("Dataset preparation completed successfully")
            return dataset, class_names, images.shape
            
        except Exception as e:
            self.logger.error(f"Unexpected error in load_and_prepare_dataset: {e}")
            return None, None, None
