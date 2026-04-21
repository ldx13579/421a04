import os
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from utils.data_processor import DataProcessor
from models.neural_network import NeuralNetwork


class Inferencer:
    TRAFFIC_SIGN_NAMES = {
        0: '速度限制 (20km/h)',
        1: '速度限制 (30km/h)',
        2: '速度限制 (50km/h)',
        3: '速度限制 (60km/h)',
        4: '速度限制 (70km/h)',
        5: '速度限制 (80km/h)',
        6: '解除速度限制 (80km/h)',
        7: '速度限制 (100km/h)',
        8: '速度限制 (120km/h)',
        9: '禁止超车',
        10: '禁止大型车超车',
        11: '交叉路口',
        12: '优先道路',
        13: '让行',
        14: '停车让行',
        15: '禁止通行',
        16: '禁止大型车驶入',
        17: '禁止驶入',
        18: '注意危险',
        19: '左转弯',
        20: '右转弯',
        21: '连续弯路',
        22: '路面不平',
        23: '路面湿滑',
        24: '道路变窄',
        25: '施工',
        26: '交通信号',
        27: '注意行人',
        28: '注意儿童',
        29: '注意自行车',
        30: '注意冰雪路面',
        31: '注意野生动物',
        32: '解除禁止超车',
        33: '向右转弯',
        34: '向左转弯',
        35: '直行',
        36: '直行和右转弯',
        37: '直行和左转弯',
        38: '靠右行驶',
        39: '靠左行驶',
        40: '环岛行驶',
        41: '解除禁止超车',
        42: '结束速度限制'
    }
    
    def __init__(self, model_path: Optional[str] = None, config: Optional[Config] = None):
        self.config = config or Config()
        self.config.ensure_directories()
        self.data_processor = DataProcessor(self.config)
        self.model = None
        self.class_names = self.TRAFFIC_SIGN_NAMES
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path: str) -> None:
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        self.model = NeuralNetwork.load_model(model_path)
        print(f"Model loaded successfully from: {model_path}")
    
    def preprocess_image(self, image_path: str) -> np.ndarray:
        preprocessed = self.data_processor.load_and_preprocess(image_path)
        return preprocessed
    
    def predict_single(self, image_path: str, return_top_k: int = 5) -> Dict[str, Any]:
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        preprocessed = self.preprocess_image(image_path)
        preprocessed_batch = np.expand_dims(preprocessed, axis=0)
        
        predictions = self.model.predict(preprocessed_batch)[0]
        predicted_class = np.argmax(predictions)
        confidence = float(predictions[predicted_class])
        
        top_k_indices = np.argsort(predictions)[::-1][:return_top_k]
        top_k_predictions = []
        
        for idx in top_k_indices:
            top_k_predictions.append({
                'class_id': int(idx),
                'class_name': self.class_names.get(idx, f'Unknown ({idx})'),
                'confidence': float(predictions[idx])
            })
        
        result = {
            'image_path': image_path,
            'predicted_class': int(predicted_class),
            'predicted_class_name': self.class_names.get(predicted_class, f'Unknown ({predicted_class})'),
            'confidence': confidence,
            'top_k_predictions': top_k_predictions,
            'all_probabilities': predictions.tolist()
        }
        
        return result
    
    def predict_batch(self, 
                       image_paths: List[str],
                       return_top_k: int = 5) -> List[Dict[str, Any]]:
        if self.model is None:
            raise ValueError("Model not loaded. Call load_model() first.")
        
        batch_results = []
        
        for image_path in image_paths:
            try:
                result = self.predict_single(image_path, return_top_k)
                batch_results.append(result)
            except Exception as e:
                batch_results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return batch_results
    
    def predict_from_directory(self, 
                                directory: str,
                                return_top_k: int = 5) -> List[Dict[str, Any]]:
        if not os.path.exists(directory):
            raise FileNotFoundError(f"Directory not found: {directory}")
        
        image_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.ppm')
        image_paths = []
        
        for filename in os.listdir(directory):
            if filename.lower().endswith(image_extensions):
                image_paths.append(os.path.join(directory, filename))
        
        if not image_paths:
            print(f"No images found in directory: {directory}")
            return []
        
        print(f"Found {len(image_paths)} images for inference")
        return self.predict_batch(image_paths, return_top_k)
    
    def visualize_prediction(self, 
                              image_path: str,
                              prediction_result: Optional[Dict[str, Any]] = None,
                              save_path: Optional[str] = None,
                              show: bool = True) -> None:
        if prediction_result is None:
            prediction_result = self.predict_single(image_path)
        
        image = self.data_processor.load_image(image_path)
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        axes[0].imshow(image)
        axes[0].set_title('Input Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        predicted_class = prediction_result['predicted_class']
        predicted_name = prediction_result['predicted_class_name']
        confidence = prediction_result['confidence']
        
        title_text = f'Predicted: {predicted_name}\nConfidence: {confidence:.2%}'
        axes[1].set_title(title_text, fontsize=12, fontweight='bold')
        
        top_k = prediction_result['top_k_predictions']
        class_names = [p['class_name'] for p in top_k]
        confidences = [p['confidence'] for p in top_k]
        
        y_pos = np.arange(len(class_names))
        colors = ['#2ecc71' if i == 0 else '#3498db' for i in range(len(class_names))]
        
        bars = axes[1].barh(y_pos, confidences, color=colors, alpha=0.7)
        axes[1].set_yticks(y_pos)
        axes[1].set_yticklabels(class_names, fontsize=10)
        axes[1].invert_yaxis()
        axes[1].set_xlabel('Confidence', fontsize=10)
        axes[1].set_xlim(0, 1.05)
        
        for bar, conf in zip(bars, confidences):
            axes[1].text(conf + 0.01, bar.get_y() + bar.get_height()/2,
                         f'{conf:.2%}', va='center', fontsize=9)
        
        axes[1].spines['top'].set_visible(False)
        axes[1].spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            directory = os.path.dirname(save_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def visualize_batch_predictions(self,
                                     image_paths: List[str],
                                     save_path: Optional[str] = None,
                                     show: bool = True) -> None:
        n_images = len(image_paths)
        if n_images == 0:
            print("No images to visualize")
            return
        
        n_cols = min(4, n_images)
        n_rows = (n_images + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
        if n_rows == 1 and n_cols == 1:
            axes = np.array([axes])
        axes = axes.flatten()
        
        for idx, (image_path, ax) in enumerate(zip(image_paths, axes)):
            try:
                result = self.predict_single(image_path, return_top_k=3)
                image = self.data_processor.load_image(image_path)
                
                ax.imshow(image)
                predicted_name = result['predicted_class_name']
                confidence = result['confidence']
                ax.set_title(f'{predicted_name}\n{confidence:.2%}', fontsize=9, fontweight='bold')
                ax.axis('off')
            except Exception as e:
                ax.text(0.5, 0.5, f'Error:\n{str(e)}', ha='center', va='center',
                        transform=ax.transAxes, fontsize=8, color='red')
                ax.axis('off')
        
        for ax in axes[len(image_paths):]:
            ax.axis('off')
        
        plt.suptitle('Batch Predictions', fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            directory = os.path.dirname(save_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Batch visualization saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def get_class_name(self, class_id: int) -> str:
        return self.class_names.get(class_id, f'Unknown ({class_id})')
    
    def print_prediction_result(self, result: Dict[str, Any], detailed: bool = True) -> None:
        print("\n" + "=" * 60)
        print("PREDICTION RESULT")
        print("=" * 60)
        print(f"Image: {result['image_path']}")
        print(f"\nPredicted Class: {result['predicted_class_name']}")
        print(f"Confidence: {result['confidence']:.2%}")
        
        if detailed and 'top_k_predictions' in result:
            print("\nTop Predictions:")
            print("-" * 60)
            for idx, pred in enumerate(result['top_k_predictions']):
                print(f"  {idx+1}. {pred['class_name']:40s} {pred['confidence']:8.2%}")
        
        print("=" * 60 + "\n")
