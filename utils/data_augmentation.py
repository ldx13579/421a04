import os
import numpy as np
from typing import List, Tuple, Optional, Callable
import cv2
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class DataAugmentation:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.augmentation_factor = self.config.AUGMENTATION_FACTOR
        self.rotation_range = self.config.ROTATION_RANGE
        self.width_shift_range = self.config.WIDTH_SHIFT_RANGE
        self.height_shift_range = self.config.HEIGHT_SHIFT_RANGE
        self.zoom_range = self.config.ZOOM_RANGE
        self.horizontal_flip = self.config.HORIZONTAL_FLIP
        self.augmentation_enabled = self.config.AUGMENTATION_ENABLED
    
    def random_rotation(self, image: np.ndarray, angle_range: Optional[int] = None) -> np.ndarray:
        angle_range = angle_range or self.rotation_range
        angle = np.random.uniform(-angle_range, angle_range)
        rows, cols = image.shape[:2]
        M = cv2.getRotationMatrix2D((cols/2, rows/2), angle, 1)
        rotated = cv2.warpAffine(image, M, (cols, rows), 
                                  flags=cv2.INTER_LINEAR, 
                                  borderMode=cv2.BORDER_REFLECT)
        return rotated
    
    def random_shift(self, 
                      image: np.ndarray, 
                      width_range: Optional[float] = None,
                      height_range: Optional[float] = None) -> np.ndarray:
        width_range = width_range or self.width_shift_range
        height_range = height_range or self.height_shift_range
        
        rows, cols = image.shape[:2]
        dx = np.random.uniform(-width_range * cols, width_range * cols)
        dy = np.random.uniform(-height_range * rows, height_range * rows)
        
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(image, M, (cols, rows),
                                  flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REFLECT)
        return shifted
    
    def random_zoom(self, image: np.ndarray, zoom_range: Optional[float] = None) -> np.ndarray:
        zoom_range = zoom_range or self.zoom_range
        zoom_factor = np.random.uniform(1 - zoom_range, 1 + zoom_range)
        
        rows, cols = image.shape[:2]
        new_rows = int(rows * zoom_factor)
        new_cols = int(cols * zoom_factor)
        
        zoomed = cv2.resize(image, (new_cols, new_rows), interpolation=cv2.INTER_LINEAR)
        
        if zoom_factor > 1:
            start_row = (new_rows - rows) // 2
            start_col = (new_cols - cols) // 2
            zoomed = zoomed[start_row:start_row+rows, start_col:start_col+cols]
        else:
            pad_row = (rows - new_rows) // 2
            pad_col = (cols - new_cols) // 2
            zoomed = cv2.copyMakeBorder(zoomed, pad_row, rows-new_rows-pad_row,
                                          pad_col, cols-new_cols-pad_col,
                                          cv2.BORDER_REFLECT)
        
        return zoomed
    
    def random_horizontal_flip(self, image: np.ndarray) -> np.ndarray:
        if np.random.random() < 0.5:
            return cv2.flip(image, 1)
        return image
    
    def random_brightness(self, image: np.ndarray, factor: float = 0.2) -> np.ndarray:
        brightness_factor = np.random.uniform(1 - factor, 1 + factor)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * brightness_factor, 0, 255)
        brightened = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        return brightened
    
    def random_contrast(self, image: np.ndarray, factor: float = 0.2) -> np.ndarray:
        contrast_factor = np.random.uniform(1 - factor, 1 + factor)
        mean = np.mean(image, axis=(0, 1), keepdims=True)
        contrasted = np.clip((image - mean) * contrast_factor + mean, 0, 255)
        return contrasted.astype(np.uint8)
    
    def random_noise(self, image: np.ndarray, mean: float = 0, var: float = 0.01) -> np.ndarray:
        sigma = var ** 0.5
        noise = np.random.normal(mean, sigma, image.shape)
        noisy = np.clip(image + noise * 255, 0, 255)
        return noisy.astype(np.uint8)
    
    def random_blur(self, image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
        if np.random.random() < 0.5:
            blurred = cv2.GaussianBlur(image, (kernel_size, kernel_size), 0)
            return blurred
        return image
    
    def apply_augmentation(self, 
                           image: np.ndarray, 
                           augmentations: Optional[List[Callable]] = None) -> np.ndarray:
        if augmentations is None:
            augmentations = [
                self.random_rotation,
                self.random_shift,
                self.random_zoom,
                self.random_brightness,
                self.random_contrast,
                self.random_noise,
                self.random_blur
            ]
        
        augmented = image.copy()
        for aug in augmentations:
            augmented = aug(augmented)
        
        return augmented
    
    def generate_augmented_images(self, 
                                    image: np.ndarray, 
                                    num_augmentations: Optional[int] = None) -> List[np.ndarray]:
        num_augmentations = num_augmentations or self.augmentation_factor
        augmented_images = []
        
        for _ in range(num_augmentations):
            augmented = self.apply_augmentation(image)
            augmented_images.append(augmented)
        
        return augmented_images
    
    def augment_dataset(self, 
                        images: np.ndarray, 
                        labels: np.ndarray,
                        augmentation_factor: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        augmentation_factor = augmentation_factor or self.augmentation_factor
        
        if augmentation_factor <= 0:
            return images, labels
        
        print(f"Augmenting dataset with factor: {augmentation_factor}")
        print(f"Original dataset size: {len(images)}")
        
        augmented_images_list = []
        augmented_labels_list = []
        
        for i in range(len(images)):
            image = images[i]
            label = labels[i]
            
            augmented_images_list.append(image)
            augmented_labels_list.append(label)
            
            augmented_images = self.generate_augmented_images(image, augmentation_factor)
            for aug_image in augmented_images:
                augmented_images_list.append(aug_image)
                augmented_labels_list.append(label)
        
        augmented_images = np.array(augmented_images_list)
        augmented_labels = np.array(augmented_labels_list)
        
        print(f"Augmented dataset size: {len(augmented_images)}")
        
        return augmented_images, augmented_labels
    
    def augment_from_directory(self, 
                                input_dir: str, 
                                output_dir: str,
                                augmentation_factor: Optional[int] = None) -> str:
        augmentation_factor = augmentation_factor or self.augmentation_factor
        
        if not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)
        
        print(f"Augmenting images from: {input_dir}")
        print(f"Saving augmented images to: {output_dir}")
        
        class_dirs = sorted([d for d in os.listdir(input_dir) 
                            if os.path.isdir(os.path.join(input_dir, d))])
        
        total_augmented = 0
        
        for class_name in class_dirs:
            class_input_path = os.path.join(input_dir, class_name)
            class_output_path = os.path.join(output_dir, class_name)
            
            if not os.path.exists(class_output_path):
                os.makedirs(class_output_path, exist_ok=True)
            
            image_count = 0
            for filename in os.listdir(class_input_path):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.ppm')):
                    image_path = os.path.join(class_input_path, filename)
                    image = cv2.imread(image_path)
                    if image is None:
                        continue
                    
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    
                    base_name = os.path.splitext(filename)[0]
                    
                    output_path = os.path.join(class_output_path, filename)
                    cv2.imwrite(output_path, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                    image_count += 1
                    
                    augmented_images = self.generate_augmented_images(image, augmentation_factor)
                    for idx, aug_image in enumerate(augmented_images):
                        aug_filename = f"{base_name}_aug_{idx}{os.path.splitext(filename)[1]}"
                        aug_output_path = os.path.join(class_output_path, aug_filename)
                        cv2.imwrite(aug_output_path, cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))
                        image_count += 1
                        total_augmented += 1
            
            print(f"  Class '{class_name}': {image_count} images")
        
        print(f"\nTotal augmented images generated: {total_augmented}")
        
        return output_dir
