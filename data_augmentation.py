import numpy as np
from PIL import Image
import random
from config import Config

class DataAugmentation:
    def __init__(self, config=None):
        self.config = config if config else Config()
        self.params = self.config.AUGMENTATION_PARAMS.copy()
        self.enabled = self.config.AUGMENTATION_ENABLED
    
    def random_rotation(self, img, angle_range=None):
        if angle_range is None:
            angle_range = self.params.get('rotation_range', 15)
        
        angle = random.uniform(-angle_range, angle_range)
        return img.rotate(angle, resample=Image.BILINEAR)
    
    def random_shift(self, img, width_shift=None, height_shift=None):
        if width_shift is None:
            width_shift = self.params.get('width_shift_range', 0.1)
        if height_shift is None:
            height_shift = self.params.get('height_shift_range', 0.1)
        
        width, height = img.size
        tx = int(random.uniform(-width_shift, width_shift) * width)
        ty = int(random.uniform(-height_shift, height_shift) * height)
        
        return img.transform(img.size, Image.AFFINE, (1, 0, tx, 0, 1, ty), resample=Image.BILINEAR)
    
    def random_zoom(self, img, zoom_range=None):
        if zoom_range is None:
            zoom_range = self.params.get('zoom_range', 0.2)
        
        zoom_factor = random.uniform(1 - zoom_range, 1 + zoom_range)
        width, height = img.size
        new_width = int(width * zoom_factor)
        new_height = int(height * zoom_factor)
        
        img_zoomed = img.resize((new_width, new_height), Image.BILINEAR)
        
        if zoom_factor > 1.0:
            left = (new_width - width) // 2
            top = (new_height - height) // 2
            img_zoomed = img_zoomed.crop((left, top, left + width, top + height))
        else:
            img_padded = Image.new(img.mode, (width, height), (0, 0, 0) if img.mode == 'RGB' else 0)
            left = (width - new_width) // 2
            top = (height - new_height) // 2
            img_padded.paste(img_zoomed, (left, top))
            img_zoomed = img_padded
        
        return img_zoomed
    
    def random_brightness(self, img, brightness_range=None):
        if brightness_range is None:
            brightness_range = self.params.get('brightness_range', [0.8, 1.2])
        
        brightness_factor = random.uniform(brightness_range[0], brightness_range[1])
        
        if img.mode == 'RGB':
            img_array = np.array(img).astype(np.float32)
            img_array = img_array * brightness_factor
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
            return Image.fromarray(img_array)
        else:
            img_array = np.array(img).astype(np.float32)
            img_array = img_array * brightness_factor
            img_array = np.clip(img_array, 0, 255).astype(np.uint8)
            return Image.fromarray(img_array)
    
    def random_horizontal_flip(self, img):
        if self.params.get('horizontal_flip', False) and random.random() < 0.5:
            return img.transpose(Image.FLIP_LEFT_RIGHT)
        return img
    
    def apply_augmentation(self, img, augmentations=None):
        if augmentations is None:
            augmentations = ['rotation', 'shift', 'zoom', 'brightness', 'flip']
        
        if 'rotation' in augmentations:
            img = self.random_rotation(img)
        if 'shift' in augmentations:
            img = self.random_shift(img)
        if 'zoom' in augmentations:
            img = self.random_zoom(img)
        if 'brightness' in augmentations:
            img = self.random_brightness(img)
        if 'flip' in augmentations:
            img = self.random_horizontal_flip(img)
        
        return img
    
    def augment_image(self, img, num_augmentations=1):
        augmented_images = []
        
        for _ in range(num_augmentations):
            augmented_img = self.apply_augmentation(img)
            augmented_images.append(augmented_img)
        
        return augmented_images
    
    def augment_batch(self, images, labels, augmentation_factor=2):
        if not self.enabled:
            return images, labels
        
        augmented_images = []
        augmented_labels = []
        
        for i, img_array in enumerate(images):
            img = Image.fromarray((img_array * 255).astype(np.uint8))
            
            augmented_images.append(img_array)
            augmented_labels.append(labels[i])
            
            for _ in range(augmentation_factor - 1):
                augmented_img = self.apply_augmentation(img)
                augmented_array = np.array(augmented_img).astype(np.float32) / 255.0
                
                if len(augmented_array.shape) == 2 and len(img_array.shape) == 3:
                    augmented_array = np.expand_dims(augmented_array, axis=-1)
                
                augmented_images.append(augmented_array)
                augmented_labels.append(labels[i])
        
        return np.array(augmented_images), np.array(augmented_labels)
    
    def augment_dataset(self, dataset, augmentation_factor=2):
        if not self.enabled:
            return dataset
        
        augmented_dataset = {}
        
        for key in dataset:
            if dataset[key] is not None:
                X, y = dataset[key]
                if key == 'train':
                    X_augmented, y_augmented = self.augment_batch(X, y, augmentation_factor)
                    augmented_dataset[key] = (X_augmented, y_augmented)
                    print(f"  Augmented {key} set: {len(X)} -> {len(X_augmented)} samples")
                else:
                    augmented_dataset[key] = (X, y)
        
        return augmented_dataset
