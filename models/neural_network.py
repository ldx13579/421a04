import os
import numpy as np
from typing import List, Tuple, Optional, Dict, Any
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class ActivationFunctions:
    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        z = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z))
    
    @staticmethod
    def sigmoid_derivative(a: np.ndarray) -> np.ndarray:
        return a * (1 - a)
    
    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0, z)
    
    @staticmethod
    def relu_derivative(z: np.ndarray) -> np.ndarray:
        return (z > 0).astype(np.float32)
    
    @staticmethod
    def tanh(z: np.ndarray) -> np.ndarray:
        return np.tanh(z)
    
    @staticmethod
    def tanh_derivative(a: np.ndarray) -> np.ndarray:
        return 1 - np.power(a, 2)
    
    @staticmethod
    def softmax(z: np.ndarray) -> np.ndarray:
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
    @staticmethod
    def softmax_derivative(a: np.ndarray, y: np.ndarray) -> np.ndarray:
        return a - y


class LossFunctions:
    @staticmethod
    def categorical_crossentropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        n_samples = y_true.shape[0]
        return -np.sum(y_true * np.log(y_pred)) / n_samples
    
    @staticmethod
    def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return np.mean(np.power(y_true - y_pred, 2))
    
    @staticmethod
    def binary_crossentropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


class Optimizers:
    class SGD:
        def __init__(self, learning_rate: float = 0.01, momentum: float = 0.0, decay: float = 0.0):
            self.learning_rate = learning_rate
            self.momentum = momentum
            self.decay = decay
            self.initial_learning_rate = learning_rate
            self.iterations = 0
            self.velocity = {}
        
        def update(self, weights: Dict[str, np.ndarray], gradients: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            if self.decay > 0:
                self.learning_rate = self.initial_learning_rate * (1.0 / (1.0 + self.decay * self.iterations))
            
            for key in weights:
                if key not in self.velocity:
                    self.velocity[key] = np.zeros_like(weights[key])
                
                self.velocity[key] = self.momentum * self.velocity[key] - self.learning_rate * gradients[key]
                weights[key] += self.velocity[key]
            
            self.iterations += 1
            return weights
    
    class Adam:
        def __init__(self, learning_rate: float = 0.001, beta1: float = 0.9, beta2: float = 0.999, epsilon: float = 1e-8):
            self.learning_rate = learning_rate
            self.beta1 = beta1
            self.beta2 = beta2
            self.epsilon = epsilon
            self.iterations = 0
            self.m = {}
            self.v = {}
        
        def update(self, weights: Dict[str, np.ndarray], gradients: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
            self.iterations += 1
            
            for key in weights:
                if key not in self.m:
                    self.m[key] = np.zeros_like(weights[key])
                    self.v[key] = np.zeros_like(weights[key])
                
                self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * gradients[key]
                self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * np.power(gradients[key], 2)
                
                m_hat = self.m[key] / (1 - np.power(self.beta1, self.iterations))
                v_hat = self.v[key] / (1 - np.power(self.beta2, self.iterations))
                
                weights[key] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            
            return weights


class NeuralNetwork:
    def __init__(self, 
                 input_size: int,
                 hidden_layers: List[int],
                 output_size: int,
                 activation: str = 'relu',
                 output_activation: str = 'softmax',
                 config: Optional[Config] = None):
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size
        self.activation_name = activation
        self.output_activation_name = output_activation
        self.config = config or Config()
        
        self._initialize_activations()
        self._initialize_weights()
        self.training_history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}
    
    def _initialize_activations(self):
        activations = {
            'sigmoid': (ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_derivative),
            'relu': (ActivationFunctions.relu, ActivationFunctions.relu_derivative),
            'tanh': (ActivationFunctions.tanh, ActivationFunctions.tanh_derivative)
        }
        self.activation, self.activation_derivative = activations[self.activation_name]
        
        output_activations = {
            'softmax': (ActivationFunctions.softmax, ActivationFunctions.softmax_derivative),
            'sigmoid': (ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_derivative),
            'tanh': (ActivationFunctions.tanh, ActivationFunctions.tanh_derivative)
        }
        self.output_activation, self.output_activation_derivative = output_activations[self.output_activation_name]
    
    def _initialize_weights(self):
        self.weights = {}
        self.biases = {}
        
        layer_sizes = [self.input_size] + self.hidden_layers + [self.output_size]
        
        for i in range(len(layer_sizes) - 1):
            limit = np.sqrt(6 / (layer_sizes[i] + layer_sizes[i + 1]))
            self.weights[f'W{i+1}'] = np.random.uniform(-limit, limit, (layer_sizes[i], layer_sizes[i + 1]))
            self.biases[f'b{i+1}'] = np.zeros((1, layer_sizes[i + 1]))
    
    def _flatten_input(self, X: np.ndarray) -> np.ndarray:
        if X.ndim > 2:
            return X.reshape(X.shape[0], -1)
        return X
    
    def forward_propagation(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        cache = {}
        X = self._flatten_input(X)
        cache['A0'] = X
        
        A = X
        n_layers = len(self.hidden_layers)
        
        for i in range(n_layers):
            W = self.weights[f'W{i+1}']
            b = self.biases[f'b{i+1}']
            Z = np.dot(A, W) + b
            A = self.activation(Z)
            cache[f'Z{i+1}'] = Z
            cache[f'A{i+1}'] = A
        
        W_out = self.weights[f'W{n_layers+1}']
        b_out = self.biases[f'b{n_layers+1}']
        Z_out = np.dot(A, W_out) + b_out
        A_out = self.output_activation(Z_out)
        cache[f'Z{n_layers+1}'] = Z_out
        cache[f'A{n_layers+1}'] = A_out
        
        return cache
    
    def backward_propagation(self, X: np.ndarray, y: np.ndarray, cache: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        gradients = {}
        n_layers = len(self.hidden_layers)
        m = X.shape[0]
        
        A_out = cache[f'A{n_layers+1}']
        
        if self.output_activation_name == 'softmax':
            dZ_out = self.output_activation_derivative(A_out, y)
        else:
            dA_out = -(y / (A_out + 1e-15)) + ((1 - y) / (1 - A_out + 1e-15))
            dZ_out = dA_out * self.output_activation_derivative(A_out)
        
        A_prev = cache[f'A{n_layers}']
        gradients[f'dW{n_layers+1}'] = np.dot(A_prev.T, dZ_out) / m
        gradients[f'db{n_layers+1}'] = np.sum(dZ_out, axis=0, keepdims=True) / m
        
        dZ = dZ_out
        
        for i in range(n_layers, 0, -1):
            W_prev = self.weights[f'W{i+1}']
            dA_prev = np.dot(dZ, W_prev.T)
            
            Z_curr = cache[f'Z{i}']
            A_curr = cache[f'A{i}']
            
            if self.activation_name == 'relu':
                dZ_prev = dA_prev * self.activation_derivative(Z_curr)
            else:
                dZ_prev = dA_prev * self.activation_derivative(A_curr)
            
            A_prev = cache[f'A{i-1}']
            gradients[f'dW{i}'] = np.dot(A_prev.T, dZ_prev) / m
            gradients[f'db{i}'] = np.sum(dZ_prev, axis=0, keepdims=True) / m
            
            dZ = dZ_prev
        
        return gradients
    
    def compute_accuracy(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        y_pred_classes = np.argmax(y_pred, axis=1)
        y_true_classes = np.argmax(y_true, axis=1) if y_true.ndim > 1 and y_true.shape[1] > 1 else y_true.flatten()
        return np.mean(y_pred_classes == y_true_classes)
    
    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None,
              y_val: Optional[np.ndarray] = None,
              epochs: int = 100,
              batch_size: int = 32,
              learning_rate: float = 0.001,
              optimizer: str = 'adam',
              loss_function: str = 'categorical_crossentropy',
              early_stopping_patience: int = 10,
              verbose: int = 1):
        
        if optimizer == 'adam':
            optimizer = Optimizers.Adam(learning_rate=learning_rate)
        else:
            optimizer = Optimizers.SGD(learning_rate=learning_rate)
        
        if loss_function == 'categorical_crossentropy':
            loss_func = LossFunctions.categorical_crossentropy
        elif loss_function == 'mean_squared_error':
            loss_func = LossFunctions.mean_squared_error
        else:
            loss_func = LossFunctions.binary_crossentropy
        
        n_samples = X_train.shape[0]
        best_val_loss = np.inf
        patience_counter = 0
        best_weights = None
        
        for epoch in range(epochs):
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            epoch_losses = []
            for start_idx in range(0, n_samples, batch_size):
                end_idx = min(start_idx + batch_size, n_samples)
                X_batch = X_shuffled[start_idx:end_idx]
                y_batch = y_shuffled[start_idx:end_idx]
                
                cache = self.forward_propagation(X_batch)
                gradients = self.backward_propagation(X_batch, y_batch, cache)
                
                weights_dict = {**self.weights, **self.biases}
                gradients_dict = {k: gradients[f'd{k}'] for k in self.weights}
                gradients_dict.update({k: gradients[f'd{k}'] for k in self.biases})
                
                updated_weights = optimizer.update(weights_dict, gradients_dict)
                
                for key in self.weights:
                    self.weights[key] = updated_weights[key]
                for key in self.biases:
                    self.biases[key] = updated_weights[key]
                
                y_pred = cache[f'A{len(self.hidden_layers)+1}']
                loss = loss_func(y_batch, y_pred)
                epoch_losses.append(loss)
            
            avg_loss = np.mean(epoch_losses)
            train_pred = self.predict(X_train)
            train_acc = self.compute_accuracy(y_train, train_pred)
            
            self.training_history['loss'].append(avg_loss)
            self.training_history['accuracy'].append(train_acc)
            
            if X_val is not None and y_val is not None:
                val_pred = self.predict(X_val)
                val_loss = loss_func(y_val, val_pred)
                val_acc = self.compute_accuracy(y_val, val_pred)
                
                self.training_history['val_loss'].append(val_loss)
                self.training_history['val_accuracy'].append(val_acc)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_weights = {
                        'weights': {k: v.copy() for k, v in self.weights.items()},
                        'biases': {k: v.copy() for k, v in self.biases.items()}
                    }
                else:
                    patience_counter += 1
                
                if verbose > 0:
                    print(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f} - accuracy: {train_acc:.4f} - "
                          f"val_loss: {val_loss:.4f} - val_accuracy: {val_acc:.4f}")
                
                if patience_counter >= early_stopping_patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    if best_weights:
                        self.weights = best_weights['weights']
                        self.biases = best_weights['biases']
                    break
            else:
                if verbose > 0:
                    print(f"Epoch {epoch+1}/{epochs} - loss: {avg_loss:.4f} - accuracy: {train_acc:.4f}")
        
        return self.training_history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        cache = self.forward_propagation(X)
        return cache[f'A{len(self.hidden_layers)+1}']
    
    def predict_classes(self, X: np.ndarray) -> np.ndarray:
        predictions = self.predict(X)
        return np.argmax(predictions, axis=1)
    
    def save_model(self, filepath: str) -> None:
        model_data = {
            'input_size': self.input_size,
            'hidden_layers': self.hidden_layers,
            'output_size': self.output_size,
            'activation_name': self.activation_name,
            'output_activation_name': self.output_activation_name,
            'weights': self.weights,
            'biases': self.biases,
            'training_history': self.training_history
        }
        np.savez(filepath, **model_data)
        print(f"Model saved to: {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'NeuralNetwork':
        model_data = np.load(filepath, allow_pickle=True)
        
        model = cls(
            input_size=int(model_data['input_size']),
            hidden_layers=model_data['hidden_layers'].tolist(),
            output_size=int(model_data['output_size']),
            activation=str(model_data['activation_name']),
            output_activation=str(model_data['output_activation_name'])
        )
        
        model.weights = {key: model_data['weights'][()][key] for key in model_data['weights'][()]}
        model.biases = {key: model_data['biases'][()][key] for key in model_data['biases'][()]}
        model.training_history = model_data['training_history'][()]
        
        print(f"Model loaded from: {filepath}")
        return model
    
    def evaluate(self, X: np.ndarray, y: np.ndarray, loss_function: str = 'categorical_crossentropy') -> Dict[str, float]:
        predictions = self.predict(X)
        
        if loss_function == 'categorical_crossentropy':
            loss = LossFunctions.categorical_crossentropy(y, predictions)
        elif loss_function == 'mean_squared_error':
            loss = LossFunctions.mean_squared_error(y, predictions)
        else:
            loss = LossFunctions.binary_crossentropy(y, predictions)
        
        accuracy = self.compute_accuracy(y, predictions)
        
        return {'loss': loss, 'accuracy': accuracy}
