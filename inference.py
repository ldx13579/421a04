import numpy as np
import os
from PIL import Image
from config import Config
from data_loader import DataLoader
from neural_network import NeuralNetwork

class InferenceEngine:
    def __init__(self, model_path=None, config=None):
        self.config = config if config else Config()
        self.data_loader = DataLoader(self.config)
        
        if model_path and os.path.exists(model_path):
            self.model = NeuralNetwork.load_model(model_path)
        else:
            self.model = None
            print(f"Warning: Model path '{model_path}' does not exist or not provided.")
            print("Please load a model using load_model() method.")
        
        self.class_names = None
    
    def load_model(self, model_path):
        if os.path.exists(model_path):
            self.model = NeuralNetwork.load_model(model_path)
            return True
        else:
            print(f"Error: Model path '{model_path}' does not exist.")
            return False
    
    def set_class_names(self, class_names):
        self.class_names = class_names
    
    def preprocess_single_image(self, image):
        if isinstance(image, str):
            img = self.data_loader.load_image(image)
        elif isinstance(image, Image.Image):
            img = image
        elif isinstance(image, np.ndarray):
            if image.max() > 1.0:
                image = image.astype(np.float32) / 255.0
            return image
        else:
            raise ValueError("Unsupported image type. Expected path, PIL Image, or numpy array.")
        
        if img is None:
            return None
        
        processed_img = self.data_loader.preprocess_image(img)
        return processed_img
    
    def predict_single(self, image, return_probs=False):
        if self.model is None:
            print("Error: No model loaded.")
            return None
        
        processed_img = self.preprocess_single_image(image)
        
        if processed_img is None:
            return None
        
        img_flat = processed_img.reshape(1, -1)
        
        predictions = self.model.predict(img_flat)
        predicted_class = np.argmax(predictions, axis=1)[0]
        confidence = predictions[0][predicted_class]
        
        result = {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'class_name': self.class_names[predicted_class] if self.class_names else None
        }
        
        if return_probs:
            result['probabilities'] = predictions[0].tolist()
        
        return result
    
    def predict_batch(self, images, return_probs=False):
        if self.model is None:
            print("Error: No model loaded.")
            return None
        
        processed_images = []
        valid_indices = []
        
        for idx, image in enumerate(images):
            processed_img = self.preprocess_single_image(image)
            if processed_img is not None:
                processed_images.append(processed_img)
                valid_indices.append(idx)
        
        if not processed_images:
            print("Error: No valid images to predict.")
            return None
        
        processed_array = np.array(processed_images)
        processed_flat = processed_array.reshape(processed_array.shape[0], -1)
        
        predictions = self.model.predict(processed_flat)
        predicted_classes = np.argmax(predictions, axis=1)
        confidences = np.max(predictions, axis=1)
        
        results = []
        for i, (pred_class, confidence) in enumerate(zip(predicted_classes, confidences)):
            result = {
                'original_index': valid_indices[i],
                'predicted_class': int(pred_class),
                'confidence': float(confidence),
                'class_name': self.class_names[pred_class] if self.class_names else None
            }
            
            if return_probs:
                result['probabilities'] = predictions[i].tolist()
            
            results.append(result)
        
        return results
    
    def predict_from_directory(self, directory_path, return_probs=False):
        if self.model is None:
            print("Error: No model loaded.")
            return None
        
        if not os.path.exists(directory_path):
            print(f"Error: Directory '{directory_path}' does not exist.")
            return None
        
        image_paths = []
        for filename in os.listdir(directory_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.ppm')):
                image_paths.append(os.path.join(directory_path, filename))
        
        if not image_paths:
            print(f"Error: No images found in '{directory_path}'.")
            return None
        
        print(f"Found {len(image_paths)} images for prediction.")
        
        return self.predict_batch(image_paths, return_probs)
    
    def get_top_k_predictions(self, image, k=5):
        if self.model is None:
            print("Error: No model loaded.")
            return None
        
        processed_img = self.preprocess_single_image(image)
        
        if processed_img is None:
            return None
        
        img_flat = processed_img.reshape(1, -1)
        
        predictions = self.model.predict(img_flat)[0]
        
        top_k_indices = np.argsort(predictions)[-k:][::-1]
        top_k_results = []
        
        for idx in top_k_indices:
            result = {
                'class': int(idx),
                'confidence': float(predictions[idx]),
                'class_name': self.class_names[idx] if self.class_names else None
            }
            top_k_results.append(result)
        
        return top_k_results
