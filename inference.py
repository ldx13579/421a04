import numpy as np
import os
from PIL import Image
from config import Config
from data_loader import DataLoader
from neural_network import NeuralNetwork
from logger import LoggerMixin

class InferenceEngine(LoggerMixin):
    def __init__(self, model_path=None, config=None):
        try:
            self.config = config if config else Config()
            self.data_loader = DataLoader(self.config)
            
            self.model = None
            self.class_names = None
            
            if model_path:
                try:
                    if os.path.exists(model_path):
                        self.model = NeuralNetwork.load_model(model_path)
                        if self.model is None:
                            self.logger.warning(f"Failed to load model from: {model_path}")
                        else:
                            self.logger.info(f"Model loaded successfully from: {model_path}")
                    else:
                        self.logger.warning(f"Model path does not exist: {model_path}")
                        self.logger.info("Please load a model using load_model() method.")
                except Exception as e:
                    self.logger.error(f"Error during model initialization: {e}")
            
            self.logger.info("InferenceEngine initialized")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize InferenceEngine: {e}")
            raise
    
    def load_model(self, model_path):
        try:
            if model_path is None:
                self.logger.error("Model path cannot be None")
                return False
            
            if not os.path.exists(model_path):
                self.logger.error(f"Model path does not exist: {model_path}")
                return False
            
            if not os.path.isfile(model_path):
                self.logger.error(f"Path is not a file: {model_path}")
                return False
            
            self.model = NeuralNetwork.load_model(model_path)
            
            if self.model is None:
                self.logger.error(f"Failed to load model from: {model_path}")
                return False
            
            self.logger.info(f"Model loaded successfully from: {model_path}")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading model: {e}")
            return False
    
    def set_class_names(self, class_names):
        try:
            if class_names is None:
                self.logger.warning("Setting class_names to None")
                self.class_names = None
                return
            
            if not isinstance(class_names, (list, tuple)):
                self.logger.error(f"Invalid class_names type: {type(class_names)}, expected list or tuple")
                return
            
            self.class_names = list(class_names)
            self.logger.info(f"Class names set: {len(self.class_names)} classes")
            
        except Exception as e:
            self.logger.error(f"Error setting class names: {e}")
    
    def _validate_and_preprocess_image(self, image):
        try:
            if isinstance(image, str):
                if not self.config.is_valid_image_file(image):
                    self.logger.warning(f"Invalid image file extension: {image}")
                    return None
                
                if not os.path.exists(image):
                    self.logger.error(f"Image file does not exist: {image}")
                    return None
                
                img = self.data_loader.load_image(image)
                if img is None:
                    self.logger.error(f"Failed to load image: {image}")
                    return None
                
                processed_img = self.data_loader.preprocess_image(img)
                return processed_img
                
            elif isinstance(image, Image.Image):
                try:
                    processed_img = self.data_loader.preprocess_image(image)
                    return processed_img
                except Exception as e:
                    self.logger.error(f"Error preprocessing PIL Image: {e}")
                    return None
                    
            elif isinstance(image, np.ndarray):
                try:
                    img_array = np.asarray(image)
                    
                    if img_array.size == 0:
                        self.logger.error("Empty numpy array provided")
                        return None
                    
                    if img_array.max() > 1.0:
                        img_array = img_array.astype(np.float32) / 255.0
                    
                    return img_array
                    
                except Exception as e:
                    self.logger.error(f"Error processing numpy array image: {e}")
                    return None
            else:
                self.logger.error(f"Unsupported image type: {type(image)}. Expected path, PIL Image, or numpy array.")
                return None
                
        except Exception as e:
            self.logger.error(f"Unexpected error in image validation: {e}")
            return None
    
    def preprocess_single_image(self, image):
        return self._validate_and_preprocess_image(image)
    
    def predict_single(self, image, return_probs=False):
        try:
            if self.model is None:
                self.logger.error("No model loaded. Please load a model first.")
                return None
            
            processed_img = self._validate_and_preprocess_image(image)
            
            if processed_img is None:
                self.logger.error("Image preprocessing failed")
                return None
            
            try:
                img_flat = processed_img.reshape(1, -1)
            except Exception as e:
                self.logger.error(f"Error reshaping image: {e}")
                return None
            
            try:
                predictions = self.model.predict(img_flat)
            except Exception as e:
                self.logger.error(f"Model prediction failed: {e}")
                return None
            
            if predictions is None:
                self.logger.error("Model returned None predictions")
                return None
            
            try:
                predicted_class = int(np.argmax(predictions, axis=1)[0])
                confidence = float(predictions[0][predicted_class])
            except Exception as e:
                self.logger.error(f"Error processing predictions: {e}")
                return None
            
            result = {
                'predicted_class': predicted_class,
                'confidence': confidence,
                'class_name': None
            }
            
            if self.class_names is not None:
                try:
                    if 0 <= predicted_class < len(self.class_names):
                        result['class_name'] = self.class_names[predicted_class]
                    else:
                        self.logger.warning(f"Predicted class {predicted_class} out of range for {len(self.class_names)} classes")
                except Exception as e:
                    self.logger.error(f"Error getting class name: {e}")
            
            if return_probs:
                try:
                    result['probabilities'] = predictions[0].tolist()
                except Exception as e:
                    self.logger.error(f"Error converting probabilities to list: {e}")
            
            self.logger.debug(f"Prediction: class={result['predicted_class']}, confidence={result['confidence']:.4f}")
            return result
            
        except Exception as e:
            self.logger.error(f"Unexpected error in predict_single: {e}")
            return None
    
    def predict_batch(self, images, return_probs=False):
        try:
            if self.model is None:
                self.logger.error("No model loaded. Please load a model first.")
                return None
            
            if images is None:
                self.logger.error("Images list is None")
                return None
            
            if not isinstance(images, (list, tuple, np.ndarray)):
                self.logger.error(f"Invalid images type: {type(images)}")
                return None
            
            if len(images) == 0:
                self.logger.warning("Empty images list provided")
                return []
            
            processed_images = []
            valid_indices = []
            skipped_count = 0
            
            for idx, image in enumerate(images):
                try:
                    processed_img = self._validate_and_preprocess_image(image)
                    if processed_img is not None:
                        processed_images.append(processed_img)
                        valid_indices.append(idx)
                    else:
                        skipped_count += 1
                        self.logger.warning(f"Skipping invalid image at index {idx}")
                except Exception as e:
                    skipped_count += 1
                    self.logger.error(f"Error processing image at index {idx}: {e}")
                    continue
            
            if skipped_count > 0:
                self.logger.warning(f"Skipped {skipped_count} invalid images out of {len(images)}")
            
            if not processed_images:
                self.logger.error("No valid images to predict after preprocessing")
                return None
            
            try:
                processed_array = np.array(processed_images)
                processed_flat = processed_array.reshape(processed_array.shape[0], -1)
            except Exception as e:
                self.logger.error(f"Error reshaping batch images: {e}")
                return None
            
            try:
                predictions = self.model.predict(processed_flat)
            except Exception as e:
                self.logger.error(f"Model batch prediction failed: {e}")
                return None
            
            if predictions is None:
                self.logger.error("Model returned None predictions for batch")
                return None
            
            try:
                predicted_classes = np.argmax(predictions, axis=1)
                confidences = np.max(predictions, axis=1)
            except Exception as e:
                self.logger.error(f"Error processing batch predictions: {e}")
                return None
            
            results = []
            for i, (pred_class, confidence) in enumerate(zip(predicted_classes, confidences)):
                try:
                    result = {
                        'original_index': int(valid_indices[i]),
                        'predicted_class': int(pred_class),
                        'confidence': float(confidence),
                        'class_name': None
                    }
                    
                    if self.class_names is not None:
                        if 0 <= int(pred_class) < len(self.class_names):
                            result['class_name'] = self.class_names[int(pred_class)]
                    
                    if return_probs:
                        result['probabilities'] = predictions[i].tolist()
                    
                    results.append(result)
                    
                except Exception as e:
                    self.logger.error(f"Error creating result for image {i}: {e}")
                    continue
            
            self.logger.info(f"Batch prediction completed: {len(results)} results")
            return results
            
        except Exception as e:
            self.logger.error(f"Unexpected error in predict_batch: {e}")
            return None
    
    def predict_from_directory(self, directory_path, return_probs=False):
        try:
            if self.model is None:
                self.logger.error("No model loaded. Please load a model first.")
                return None
            
            if directory_path is None:
                self.logger.error("Directory path is None")
                return None
            
            if not os.path.exists(directory_path):
                self.logger.error(f"Directory does not exist: {directory_path}")
                return None
            
            if not os.path.isdir(directory_path):
                self.logger.error(f"Path is not a directory: {directory_path}")
                return None
            
            image_paths = []
            try:
                for filename in os.listdir(directory_path):
                    if self.config.is_valid_image_file(filename):
                        full_path = os.path.join(directory_path, filename)
                        if os.path.isfile(full_path):
                            image_paths.append(full_path)
            except Exception as e:
                self.logger.error(f"Error listing directory {directory_path}: {e}")
                return None
            
            if not image_paths:
                self.logger.warning(f"No valid images found in directory: {directory_path}")
                return None
            
            self.logger.info(f"Found {len(image_paths)} images for prediction in: {directory_path}")
            
            return self.predict_batch(image_paths, return_probs)
            
        except Exception as e:
            self.logger.error(f"Unexpected error in predict_from_directory: {e}")
            return None
    
    def get_top_k_predictions(self, image, k=5):
        try:
            if self.model is None:
                self.logger.error("No model loaded. Please load a model first.")
                return None
            
            if k is None or k <= 0:
                self.logger.error(f"Invalid k value: {k}, must be positive")
                return None
            
            processed_img = self._validate_and_preprocess_image(image)
            
            if processed_img is None:
                self.logger.error("Image preprocessing failed")
                return None
            
            try:
                img_flat = processed_img.reshape(1, -1)
            except Exception as e:
                self.logger.error(f"Error reshaping image: {e}")
                return None
            
            try:
                predictions = self.model.predict(img_flat)
            except Exception as e:
                self.logger.error(f"Model prediction failed: {e}")
                return None
            
            if predictions is None:
                self.logger.error("Model returned None predictions")
                return None
            
            try:
                predictions = predictions[0]
                num_classes = len(predictions)
                k = min(k, num_classes)
                
                top_k_indices = np.argsort(predictions)[-k:][::-1]
                top_k_results = []
                
                for idx in top_k_indices:
                    try:
                        result = {
                            'class': int(idx),
                            'confidence': float(predictions[idx]),
                            'class_name': None
                        }
                        
                        if self.class_names is not None:
                            if 0 <= int(idx) < len(self.class_names):
                                result['class_name'] = self.class_names[int(idx)]
                        
                        top_k_results.append(result)
                        
                    except Exception as e:
                        self.logger.error(f"Error creating top-k result for class {idx}: {e}")
                        continue
                
                self.logger.debug(f"Top-{k} predictions generated")
                return top_k_results
                
            except Exception as e:
                self.logger.error(f"Error processing top-k predictions: {e}")
                return None
                
        except Exception as e:
            self.logger.error(f"Unexpected error in get_top_k_predictions: {e}")
            return None
