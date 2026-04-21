import os
import numpy as np
from typing import Dict, Optional, Tuple, Any
import matplotlib.pyplot as plt
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config
from utils.data_processor import DataProcessor
from utils.data_augmentation import DataAugmentation
from models.neural_network import NeuralNetwork


class Trainer:
    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.config.ensure_directories()
        self.data_processor = DataProcessor(self.config)
        self.data_augmentation = DataAugmentation(self.config)
        self.model = None
        self.training_history = None
    
    def prepare_data(self, 
                      data_directory: Optional[str] = None,
                      use_augmentation: bool = True,
                      save_processed: bool = True) -> Tuple[Tuple[np.ndarray, np.ndarray],
                                                               Tuple[np.ndarray, np.ndarray],
                                                               Tuple[np.ndarray, np.ndarray]]:
        data_directory = data_directory or self.config.RAW_DATA_DIR
        
        if not os.path.exists(data_directory):
            raise ValueError(f"Data directory not found: {data_directory}")
        
        (X_train, y_train), (X_valid, y_valid), (X_test, y_test) = self.data_processor.prepare_dataset(
            data_directory, save_processed
        )
        
        if use_augmentation and self.config.AUGMENTATION_ENABLED:
            print("\nApplying data augmentation to training set...")
            X_train, y_train = self.data_augmentation.augment_dataset(
                X_train, y_train, self.config.AUGMENTATION_FACTOR
            )
        
        return (X_train, y_train), (X_valid, y_valid), (X_test, y_test)
    
    def build_model(self, 
                    input_size: Optional[int] = None,
                    hidden_layers: Optional[list] = None,
                    output_size: Optional[int] = None,
                    activation: Optional[str] = None,
                    output_activation: Optional[str] = None) -> NeuralNetwork:
        input_size = input_size or self.config.INPUT_SIZE
        hidden_layers = hidden_layers or self.config.HIDDEN_LAYERS
        output_size = output_size or self.config.OUTPUT_SIZE
        activation = activation or self.config.ACTIVATION_FUNCTION
        output_activation = output_activation or self.config.OUTPUT_ACTIVATION
        
        print(f"\nBuilding neural network:")
        print(f"  Input size: {input_size}")
        print(f"  Hidden layers: {hidden_layers}")
        print(f"  Output size: {output_size}")
        print(f"  Activation: {activation}")
        print(f"  Output activation: {output_activation}")
        
        self.model = NeuralNetwork(
            input_size=input_size,
            hidden_layers=hidden_layers,
            output_size=output_size,
            activation=activation,
            output_activation=output_activation,
            config=self.config
        )
        
        return self.model
    
    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_valid: Optional[np.ndarray] = None,
              y_valid: Optional[np.ndarray] = None,
              epochs: Optional[int] = None,
              batch_size: Optional[int] = None,
              learning_rate: Optional[float] = None,
              optimizer: Optional[str] = None,
              loss_function: Optional[str] = None,
              early_stopping_patience: Optional[int] = None,
              verbose: int = 1,
              save_best_model: bool = True) -> Dict[str, list]:
        
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        epochs = epochs or self.config.EPOCHS
        batch_size = batch_size or self.config.BATCH_SIZE
        learning_rate = learning_rate or self.config.LEARNING_RATE
        optimizer = optimizer or self.config.OPTIMIZER
        loss_function = loss_function or self.config.LOSS_FUNCTION
        early_stopping_patience = early_stopping_patience or self.config.EARLY_STOPPING_PATIENCE
        
        print(f"\nTraining configuration:")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Optimizer: {optimizer}")
        print(f"  Loss function: {loss_function}")
        print(f"  Early stopping patience: {early_stopping_patience}")
        
        print(f"\nStarting training...")
        print(f"Training samples: {len(X_train)}")
        if X_valid is not None:
            print(f"Validation samples: {len(X_valid)}")
        
        self.training_history = self.model.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_valid,
            y_val=y_valid,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            optimizer=optimizer,
            loss_function=loss_function,
            early_stopping_patience=early_stopping_patience,
            verbose=verbose
        )
        
        if save_best_model:
            self.save_model(self.config.BEST_MODEL_PATH)
        
        return self.training_history
    
    def evaluate(self, 
                 X_test: np.ndarray, 
                 y_test: np.ndarray,
                 loss_function: Optional[str] = None) -> Dict[str, float]:
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        loss_function = loss_function or self.config.LOSS_FUNCTION
        
        print("\nEvaluating model on test set...")
        results = self.model.evaluate(X_test, y_test, loss_function)
        
        print(f"Test Loss: {results['loss']:.4f}")
        print(f"Test Accuracy: {results['accuracy']:.4f}")
        
        return results
    
    def save_model(self, filepath: str) -> None:
        if self.model is None:
            raise ValueError("Model not built. Call build_model() first.")
        
        directory = os.path.dirname(filepath)
        if directory and not os.path.exists(directory):
            os.makedirs(directory, exist_ok=True)
        
        self.model.save_model(filepath)
    
    def load_model(self, filepath: str) -> NeuralNetwork:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        self.model = NeuralNetwork.load_model(filepath)
        return self.model
    
    def plot_training_history(self, 
                               save_path: Optional[str] = None,
                               show: bool = True) -> None:
        if self.training_history is None:
            raise ValueError("No training history available. Train the model first.")
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(self.training_history['loss'], label='Training Loss')
        if 'val_loss' in self.training_history and len(self.training_history['val_loss']) > 0:
            axes[0].plot(self.training_history['val_loss'], label='Validation Loss')
        axes[0].set_title('Loss History')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True)
        
        axes[1].plot(self.training_history['accuracy'], label='Training Accuracy')
        if 'val_accuracy' in self.training_history and len(self.training_history['val_accuracy']) > 0:
            axes[1].plot(self.training_history['val_accuracy'], label='Validation Accuracy')
        axes[1].set_title('Accuracy History')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            directory = os.path.dirname(save_path)
            if directory and not os.path.exists(directory):
                os.makedirs(directory, exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Training history plot saved to: {save_path}")
        
        if show:
            plt.show()
        else:
            plt.close()
    
    def full_training_pipeline(self,
                                data_directory: Optional[str] = None,
                                use_augmentation: bool = True,
                                epochs: Optional[int] = None,
                                batch_size: Optional[int] = None,
                                learning_rate: Optional[float] = None,
                                optimizer: Optional[str] = None,
                                save_best_model: bool = True,
                                plot_history: bool = True) -> Tuple[NeuralNetwork, Dict[str, Any]]:
        data_directory = data_directory or self.config.RAW_DATA_DIR
        
        (X_train, y_train), (X_valid, y_valid), (X_test, y_test) = self.prepare_data(
            data_directory, use_augmentation, save_processed=True
        )
        
        self.build_model()
        
        history = self.train(
            X_train=X_train,
            y_train=y_train,
            X_valid=X_valid,
            y_valid=y_valid,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            optimizer=optimizer,
            save_best_model=save_best_model
        )
        
        test_results = self.evaluate(X_test, y_test)
        
        if plot_history and self.config.VISUALIZATION_ENABLED:
            plot_path = os.path.join(self.config.PLOTS_DIR, 'training_history.png')
            self.plot_training_history(save_path=plot_path, show=False)
        
        results = {
            'training_history': history,
            'test_results': test_results,
            'train_samples': len(X_train),
            'valid_samples': len(X_valid),
            'test_samples': len(X_test)
        }
        
        return self.model, results
