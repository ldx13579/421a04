import numpy as np
from PIL import Image
import random
from config import Config
from logger import LoggerMixin

class DataAugmentation(LoggerMixin):
    def __init__(self, config=None):
        try:
            self.config = config if config else Config()
            self.params = self.config.AUGMENTATION_PARAMS.copy()
            self.enabled = self.config.AUGMENTATION_ENABLED
            
            self.logger.info(f"DataAugmentation initialized: enabled={self.enabled}")
            self.logger.debug(f"Augmentation parameters: {self.params}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize DataAugmentation: {e}")
            raise
    
    def random_rotation(self, img, angle_range=None):
        try:
            if img is None:
                self.logger.error("Cannot rotate None image")
                return None
            
            if not isinstance(img, Image.Image):
                self.logger.error(f"Invalid image type for rotation: {type(img)}")
                return None
            
            if angle_range is None:
                angle_range = self.params.get('rotation_range', 15)
            
            try:
                angle = random.uniform(-angle_range, angle_range)
            except Exception as e:
                self.logger.warning(f"Random angle generation failed, using 0: {e}")
                angle = 0
            
            try:
                rotated = img.rotate(angle, resample=Image.BILINEAR)
                return rotated
            except Exception as e:
                self.logger.error(f"Image rotation failed: {e}")
                return img
                
        except Exception as e:
            self.logger.error(f"Unexpected error in random_rotation: {e}")
            return img
    
    def random_shift(self, img, width_shift=None, height_shift=None):
        try:
            if img is None:
                self.logger.error("Cannot shift None image")
                return None
            
            if not isinstance(img, Image.Image):
                self.logger.error(f"Invalid image type for shift: {type(img)}")
                return None
            
            if width_shift is None:
                width_shift = self.params.get('width_shift_range', 0.1)
            if height_shift is None:
                height_shift = self.params.get('height_shift_range', 0.1)
            
            try:
                width, height = img.size
                tx = int(random.uniform(-width_shift, width_shift) * width)
                ty = int(random.uniform(-height_shift, height_shift) * height)
            except Exception as e:
                self.logger.warning(f"Shift parameters generation failed, using 0: {e}")
                tx, ty = 0, 0
            
            try:
                shifted = img.transform(img.size, Image.AFFINE, (1, 0, tx, 0, 1, ty), resample=Image.BILINEAR)
                return shifted
            except Exception as e:
                self.logger.error(f"Image shift transformation failed: {e}")
                return img
                
        except Exception as e:
            self.logger.error(f"Unexpected error in random_shift: {e}")
            return img
    
    def random_zoom(self, img, zoom_range=None):
        try:
            if img is None:
                self.logger.error("Cannot zoom None image")
                return None
            
            if not isinstance(img, Image.Image):
                self.logger.error(f"Invalid image type for zoom: {type(img)}")
                return None
            
            if zoom_range is None:
                zoom_range = self.params.get('zoom_range', 0.2)
            
            try:
                zoom_factor = random.uniform(1 - zoom_range, 1 + zoom_range)
            except Exception as e:
                self.logger.warning(f"Zoom factor generation failed, using 1.0: {e}")
                zoom_factor = 1.0
            
            try:
                width, height = img.size
                new_width = max(1, int(width * zoom_factor))
                new_height = max(1, int(height * zoom_factor))
                
                img_zoomed = img.resize((new_width, new_height), Image.BILINEAR)
                
                if zoom_factor > 1.0:
                    left = max(0, (new_width - width) // 2)
                    top = max(0, (new_height - height) // 2)
                    right = min(left + width, new_width)
                    bottom = min(top + height, new_height)
                    img_zoomed = img_zoomed.crop((left, top, right, bottom))
                    
                    if img_zoomed.size != (width, height):
                        img_zoomed = img_zoomed.resize((width, height), Image.BILINEAR)
                else:
                    try:
                        fill_color = (0, 0, 0) if img.mode == 'RGB' else 0
                        img_padded = Image.new(img.mode, (width, height), fill_color)
                        left = max(0, (width - new_width) // 2)
                        top = max(0, (height - new_height) // 2)
                        img_padded.paste(img_zoomed, (left, top))
                        img_zoomed = img_padded
                    except Exception as e:
                        self.logger.warning(f"Image padding failed, using resized image: {e}")
                        img_zoomed = img_zoomed.resize((width, height), Image.BILINEAR)
                
                return img_zoomed
                
            except Exception as e:
                self.logger.error(f"Image zoom operation failed: {e}")
                return img
                
        except Exception as e:
            self.logger.error(f"Unexpected error in random_zoom: {e}")
            return img
    
    def random_brightness(self, img, brightness_range=None):
        try:
            if img is None:
                self.logger.error("Cannot adjust brightness of None image")
                return None
            
            if not isinstance(img, Image.Image):
                self.logger.error(f"Invalid image type for brightness adjustment: {type(img)}")
                return None
            
            if brightness_range is None:
                brightness_range = self.params.get('brightness_range', [0.8, 1.2])
            
            try:
                if isinstance(brightness_range, (list, tuple)) and len(brightness_range) >= 2:
                    brightness_factor = random.uniform(brightness_range[0], brightness_range[1])
                else:
                    self.logger.warning(f"Invalid brightness_range: {brightness_range}, using 1.0")
                    brightness_factor = 1.0
            except Exception as e:
                self.logger.warning(f"Brightness factor generation failed, using 1.0: {e}")
                brightness_factor = 1.0
            
            try:
                img_array = np.array(img).astype(np.float32)
                img_array = img_array * brightness_factor
                img_array = np.clip(img_array, 0, 255).astype(np.uint8)
                
                adjusted = Image.fromarray(img_array)
                return adjusted
                
            except Exception as e:
                self.logger.error(f"Brightness adjustment failed: {e}")
                return img
                
        except Exception as e:
            self.logger.error(f"Unexpected error in random_brightness: {e}")
            return img
    
    def random_horizontal_flip(self, img):
        try:
            if img is None:
                self.logger.error("Cannot flip None image")
                return None
            
            if not isinstance(img, Image.Image):
                self.logger.error(f"Invalid image type for flip: {type(img)}")
                return None
            
            try:
                if self.params.get('horizontal_flip', False) and random.random() < 0.5:
                    return img.transpose(Image.FLIP_LEFT_RIGHT)
            except Exception as e:
                self.logger.warning(f"Horizontal flip failed: {e}")
            
            return img
            
        except Exception as e:
            self.logger.error(f"Unexpected error in random_horizontal_flip: {e}")
            return img
    
    def apply_augmentation(self, img, augmentations=None):
        try:
            if img is None:
                self.logger.error("Cannot apply augmentation to None image")
                return None
            
            if augmentations is None:
                augmentations = ['rotation', 'shift', 'zoom', 'brightness', 'flip']
            
            current_img = img
            
            augmentation_order = list(augmentations)
            random.shuffle(augmentation_order)
            
            for aug_type in augmentation_order:
                try:
                    if aug_type == 'rotation':
                        current_img = self.random_rotation(current_img)
                    elif aug_type == 'shift':
                        current_img = self.random_shift(current_img)
                    elif aug_type == 'zoom':
                        current_img = self.random_zoom(current_img)
                    elif aug_type == 'brightness':
                        current_img = self.random_brightness(current_img)
                    elif aug_type == 'flip':
                        current_img = self.random_horizontal_flip(current_img)
                    else:
                        self.logger.warning(f"Unknown augmentation type: {aug_type}")
                    
                    if current_img is None:
                        self.logger.warning(f"Augmentation {aug_type} returned None, using original image")
                        current_img = img
                        
                except Exception as e:
                    self.logger.warning(f"Augmentation {aug_type} failed: {e}")
                    continue
            
            return current_img
            
        except Exception as e:
            self.logger.error(f"Unexpected error in apply_augmentation: {e}")
            return img if img is not None else None
    
    def augment_image(self, img, num_augmentations=1):
        try:
            if img is None:
                self.logger.error("Cannot augment None image")
                return []
            
            if num_augmentations <= 0:
                self.logger.warning(f"Invalid num_augmentations: {num_augmentations}, must be positive")
                return []
            
            augmented_images = []
            
            for i in range(num_augmentations):
                try:
                    augmented_img = self.apply_augmentation(img)
                    if augmented_img is not None:
                        augmented_images.append(augmented_img)
                    else:
                        self.logger.warning(f"Augmentation {i+1} returned None, skipping")
                except Exception as e:
                    self.logger.error(f"Augmentation {i+1} failed: {e}")
                    continue
            
            self.logger.debug(f"Generated {len(augmented_images)} augmented images")
            return augmented_images
            
        except Exception as e:
            self.logger.error(f"Unexpected error in augment_image: {e}")
            return []
    
    def augment_batch(self, images, labels, augmentation_factor=2):
        try:
            if not self.enabled:
                self.logger.info("Data augmentation is disabled, returning original data")
                return images, labels
            
            if images is None or labels is None:
                self.logger.error("Images or labels cannot be None")
                return images, labels
            
            if len(images) != len(labels):
                self.logger.error(f"Images and labels length mismatch: {len(images)} vs {len(labels)}")
                return images, labels
            
            if augmentation_factor <= 1:
                self.logger.info(f"Augmentation factor {augmentation_factor} <= 1, no augmentation needed")
                return images, labels
            
            augmented_images = []
            augmented_labels = []
            skipped_count = 0
            
            for i, img_array in enumerate(images):
                try:
                    if img_array is None:
                        self.logger.warning(f"Image array at index {i} is None, skipping")
                        skipped_count += 1
                        continue
                    
                    try:
                        img = Image.fromarray((img_array * 255).astype(np.uint8))
                    except Exception as e:
                        self.logger.error(f"Failed to convert array to image at index {i}: {e}")
                        skipped_count += 1
                        continue
                    
                    augmented_images.append(img_array)
                    augmented_labels.append(labels[i])
                    
                    for aug_idx in range(augmentation_factor - 1):
                        try:
                            augmented_img = self.apply_augmentation(img)
                            
                            if augmented_img is None:
                                self.logger.warning(f"Augmentation {aug_idx+1} for image {i} returned None, skipping")
                                continue
                            
                            augmented_array = np.array(augmented_img).astype(np.float32) / 255.0
                            
                            if len(augmented_array.shape) == 2 and len(img_array.shape) == 3:
                                augmented_array = np.expand_dims(augmented_array, axis=-1)
                            elif len(augmented_array.shape) == 3 and len(img_array.shape) == 2:
                                augmented_array = augmented_array[:, :, 0]
                            
                            if augmented_array.shape == img_array.shape:
                                augmented_images.append(augmented_array)
                                augmented_labels.append(labels[i])
                            else:
                                self.logger.warning(f"Augmented array shape mismatch: {augmented_array.shape} vs {img_array.shape}")
                                
                        except Exception as e:
                            self.logger.error(f"Augmentation {aug_idx+1} for image {i} failed: {e}")
                            continue
                            
                except Exception as e:
                    self.logger.error(f"Error processing image {i}: {e}")
                    skipped_count += 1
                    continue
            
            if skipped_count > 0:
                self.logger.warning(f"Skipped {skipped_count} images during augmentation")
            
            if not augmented_images:
                self.logger.error("No augmented images generated, returning original data")
                return images, labels
            
            try:
                augmented_images_np = np.array(augmented_images)
                augmented_labels_np = np.array(augmented_labels)
                
                self.logger.info(f"Augmentation completed: {len(images)} -> {len(augmented_images_np)} samples")
                return augmented_images_np, augmented_labels_np
                
            except Exception as e:
                self.logger.error(f"Failed to convert to numpy arrays: {e}")
                return images, labels
                
        except Exception as e:
            self.logger.error(f"Unexpected error in augment_batch: {e}")
            return images, labels
    
    def augment_dataset(self, dataset, augmentation_factor=2):
        try:
            if not self.enabled:
                self.logger.info("Data augmentation is disabled, returning original dataset")
                return dataset
            
            if dataset is None:
                self.logger.error("Dataset cannot be None")
                return dataset
            
            augmented_dataset = {}
            
            for key in dataset:
                try:
                    if dataset[key] is None:
                        self.logger.debug(f"Dataset key {key} is None, skipping")
                        augmented_dataset[key] = None
                        continue
                    
                    X, y = dataset[key]
                    
                    if key == 'train':
                        self.logger.info(f"Augmenting {key} set...")
                        X_augmented, y_augmented = self.augment_batch(X, y, augmentation_factor)
                        augmented_dataset[key] = (X_augmented, y_augmented)
                        self.logger.info(f"  {key} set: {len(X)} -> {len(X_augmented)} samples")
                    else:
                        self.logger.debug(f"Not augmenting {key} set (only train set is augmented)")
                        augmented_dataset[key] = (X, y)
                        
                except Exception as e:
                    self.logger.error(f"Error augmenting dataset key {key}: {e}")
                    augmented_dataset[key] = dataset[key]
                    continue
            
            return augmented_dataset
            
        except Exception as e:
            self.logger.error(f"Unexpected error in augment_dataset: {e}")
            return dataset
