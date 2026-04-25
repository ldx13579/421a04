import numpy as np
import pickle
import os
from config import Config
from logger import LoggerMixin

class ActivationFunctions:
    @staticmethod
    def sigmoid(z):
        try:
            return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
        except Exception as e:
            print(f"Error in sigmoid activation: {e}")
            return np.zeros_like(z)
    
    @staticmethod
    def sigmoid_derivative(z):
        try:
            s = ActivationFunctions.sigmoid(z)
            return s * (1 - s)
        except Exception as e:
            print(f"Error in sigmoid derivative: {e}")
            return np.zeros_like(z)
    
    @staticmethod
    def relu(z):
        try:
            return np.maximum(0, z)
        except Exception as e:
            print(f"Error in relu activation: {e}")
            return np.zeros_like(z)
    
    @staticmethod
    def relu_derivative(z):
        try:
            return np.where(z > 0, 1, 0)
        except Exception as e:
            print(f"Error in relu derivative: {e}")
            return np.zeros_like(z)
    
    @staticmethod
    def tanh(z):
        try:
            return np.tanh(z)
        except Exception as e:
            print(f"Error in tanh activation: {e}")
            return np.zeros_like(z)
    
    @staticmethod
    def tanh_derivative(z):
        try:
            return 1.0 - np.square(np.tanh(z))
        except Exception as e:
            print(f"Error in tanh derivative: {e}")
            return np.ones_like(z)
    
    @staticmethod
    def softmax(z):
        try:
            exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
            return exp_z / np.sum(exp_z, axis=1, keepdims=True)
        except Exception as e:
            print(f"Error in softmax activation: {e}")
            return np.ones_like(z) / z.shape[1]
    
    @staticmethod
    def get_activation(name):
        activations = {
            'sigmoid': (ActivationFunctions.sigmoid, ActivationFunctions.sigmoid_derivative),
            'relu': (ActivationFunctions.relu, ActivationFunctions.relu_derivative),
            'tanh': (ActivationFunctions.tanh, ActivationFunctions.tanh_derivative),
            'softmax': (ActivationFunctions.softmax, None)
        }
        return activations.get(name.lower(), (ActivationFunctions.relu, ActivationFunctions.relu_derivative))

class LossFunctions:
    @staticmethod
    def cross_entropy(y_pred, y_true):
        try:
            epsilon = 1e-10
            y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
            return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
        except Exception as e:
            print(f"Error in cross entropy loss: {e}")
            return float('inf')
    
    @staticmethod
    def cross_entropy_derivative(y_pred, y_true):
        try:
            return y_pred - y_true
        except Exception as e:
            print(f"Error in cross entropy derivative: {e}")
            return np.zeros_like(y_pred)
    
    @staticmethod
    def mean_squared_error(y_pred, y_true):
        try:
            return np.mean(np.square(y_pred - y_true))
        except Exception as e:
            print(f"Error in MSE loss: {e}")
            return float('inf')
    
    @staticmethod
    def mean_squared_error_derivative(y_pred, y_true):
        try:
            return 2 * (y_pred - y_true) / y_pred.shape[0]
        except Exception as e:
            print(f"Error in MSE derivative: {e}")
            return np.zeros_like(y_pred)

class NeuralNetwork(LoggerMixin):
    def __init__(self, input_size, hidden_layers, output_size, config=None):
        try:
            self.config = config if config else Config()
            self.input_size = input_size
            self.hidden_layers = hidden_layers if hidden_layers else self.config.HIDDEN_LAYERS
            self.output_size = output_size
            self.random_seed = self.config.RANDOM_SEED
            
            if input_size <= 0:
                self.logger.error(f"Invalid input size: {input_size}")
                raise ValueError(f"Input size must be positive, got {input_size}")
            
            if output_size <= 0:
                self.logger.error(f"Invalid output size: {output_size}")
                raise ValueError(f"Output size must be positive, got {output_size}")
            
            np.random.seed(self.random_seed)
            
            self.weights = []
            self.biases = []
            
            self._initialize_weights()
            
            self.activation, self.activation_derivative = ActivationFunctions.get_activation(self.config.ACTIVATION)
            self.output_activation, _ = ActivationFunctions.get_activation(self.config.OUTPUT_ACTIVATION)
            
            self.loss_function = LossFunctions.cross_entropy
            self.loss_derivative = LossFunctions.cross_entropy_derivative
            
            self.training_history = {
                'train_loss': [],
                'train_accuracy': [],
                'val_loss': [],
                'val_accuracy': []
            }
            
            self.logger.info(f"NeuralNetwork initialized: input={input_size}, hidden={self.hidden_layers}, output={output_size}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize NeuralNetwork: {e}")
            raise
    
    def _initialize_weights(self):
        try:
            layer_sizes = [self.input_size] + self.hidden_layers + [self.output_size]
            
            self.logger.info(f"Initializing weights for layers: {layer_sizes}")
            
            for i in range(len(layer_sizes) - 1):
                fan_in = layer_sizes[i]
                fan_out = layer_sizes[i + 1]
                
                if fan_in <= 0 or fan_out <= 0:
                    self.logger.error(f"Invalid layer size: fan_in={fan_in}, fan_out={fan_out}")
                    raise ValueError(f"Layer sizes must be positive")
                
                limit = np.sqrt(6.0 / (fan_in + fan_out))
                weight = np.random.uniform(-limit, limit, (fan_in, fan_out))
                bias = np.zeros((1, fan_out))
                
                self.weights.append(weight)
                self.biases.append(bias)
                
                self.logger.debug(f"Layer {i}: weights shape {weight.shape}, bias shape {bias.shape}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize weights: {e}")
            raise
    
    def forward(self, X, training=True):
        try:
            if X is None:
                self.logger.error("Input X is None in forward pass")
                return None, None
            
            X = np.asarray(X)
            if X.ndim == 1:
                X = X.reshape(1, -1)
            
            if X.shape[1] != self.input_size:
                self.logger.error(f"Input size mismatch: expected {self.input_size}, got {X.shape[1]}")
                return None, None
            
            activations = [X]
            z_values = []
            
            for i in range(len(self.weights) - 1):
                try:
                    z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
                    z_values.append(z)
                    a = self.activation(z)
                    
                    if training and self.config.DROPOUT_RATE > 0:
                        try:
                            dropout_mask = (np.random.rand(*a.shape) > self.config.DROPOUT_RATE).astype(float)
                            a *= dropout_mask
                            a /= (1 - self.config.DROPOUT_RATE)
                        except Exception as e:
                            self.logger.warning(f"Dropout failed, continuing without: {e}")
                    
                    activations.append(a)
                    
                except Exception as e:
                    self.logger.error(f"Error in hidden layer {i}: {e}")
                    return None, None
            
            try:
                z_output = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
                z_values.append(z_output)
                output = self.output_activation(z_output)
                activations.append(output)
            except Exception as e:
                self.logger.error(f"Error in output layer: {e}")
                return None, None
            
            return activations, z_values
            
        except Exception as e:
            self.logger.error(f"Forward pass failed: {e}")
            return None, None
    
    def backward(self, activations, z_values, y_true):
        try:
            if activations is None or z_values is None or y_true is None:
                self.logger.error("None values passed to backward pass")
                return None
            
            y_true = np.asarray(y_true)
            m = y_true.shape[0]
            
            if m <= 0:
                self.logger.error("Empty batch in backward pass")
                return None
            
            gradients = {
                'weights': [],
                'biases': []
            }
            
            try:
                delta = self.loss_derivative(activations[-1], y_true)
            except Exception as e:
                self.logger.error(f"Error computing loss derivative: {e}")
                return None
            
            for i in range(len(self.weights) - 1, -1, -1):
                try:
                    dW = np.dot(activations[i].T, delta) / m
                    
                    if self.config.REGULARIZATION > 0:
                        dW += self.config.REGULARIZATION * self.weights[i]
                    
                    db = np.sum(delta, axis=0, keepdims=True) / m
                    
                    gradients['weights'].insert(0, dW)
                    gradients['biases'].insert(0, db)
                    
                    if i > 0:
                        try:
                            delta = np.dot(delta, self.weights[i].T) * self.activation_derivative(z_values[i - 1])
                        except Exception as e:
                            self.logger.error(f"Error computing delta for layer {i}: {e}")
                            return None
                            
                except Exception as e:
                    self.logger.error(f"Error computing gradient for layer {i}: {e}")
                    return None
            
            return gradients
            
        except Exception as e:
            self.logger.error(f"Backward pass failed: {e}")
            return None
    
    def predict(self, X):
        try:
            if X is None:
                self.logger.error("None input to predict")
                return None
            
            if X.ndim == 1:
                X = X.reshape(1, -1)
            elif X.ndim > 2:
                X = X.reshape(X.shape[0], -1)
            
            activations, _ = self.forward(X, training=False)
            
            if activations is None:
                self.logger.error("Forward pass failed in predict")
                return None
            
            return activations[-1]
            
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            return None
    
    def predict_classes(self, X):
        try:
            predictions = self.predict(X)
            
            if predictions is None:
                self.logger.error("Predict failed in predict_classes")
                return None
            
            return np.argmax(predictions, axis=1)
            
        except Exception as e:
            self.logger.error(f"Class prediction failed: {e}")
            return None
    
    def calculate_accuracy(self, y_pred, y_true):
        try:
            if y_pred is None or y_true is None:
                self.logger.error("None values in calculate_accuracy")
                return 0.0
            
            y_pred = np.asarray(y_pred)
            y_true = np.asarray(y_true)
            
            if y_true.ndim > 1 and y_true.shape[1] > 1:
                y_true_classes = np.argmax(y_true, axis=1)
            else:
                y_true_classes = y_true
            
            if y_pred.ndim > 1 and y_pred.shape[1] > 1:
                y_pred_classes = np.argmax(y_pred, axis=1)
            else:
                y_pred_classes = y_pred
            
            if len(y_pred_classes) != len(y_true_classes):
                self.logger.warning(f"Prediction and label length mismatch: {len(y_pred_classes)} vs {len(y_true_classes)}")
                return 0.0
            
            return np.mean(y_pred_classes == y_true_classes)
            
        except Exception as e:
            self.logger.error(f"Accuracy calculation failed: {e}")
            return 0.0
    
    def save_model(self, filepath):
        try:
            if filepath is None:
                self.logger.error("None filepath provided for save_model")
                return False
            
            self.config.ensure_output_dir(filepath)
            
            model_data = {
                'input_size': self.input_size,
                'hidden_layers': self.hidden_layers,
                'output_size': self.output_size,
                'weights': self.weights,
                'biases': self.biases,
                'training_history': self.training_history,
                'config': self.config
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(model_data, f)
            
            self.logger.info(f"Model saved to {filepath}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save model to {filepath}: {e}")
            return False
    
    @classmethod
    def load_model(cls, filepath):
        try:
            if filepath is None:
                print(f"Error: None filepath provided for load_model")
                return None
            
            if not os.path.exists(filepath):
                print(f"Error: Model file does not exist: {filepath}")
                return None
            
            with open(filepath, 'rb') as f:
                model_data = pickle.load(f)
            
            required_keys = ['input_size', 'hidden_layers', 'output_size', 'weights', 'biases']
            for key in required_keys:
                if key not in model_data:
                    print(f"Error: Invalid model file - missing key: {key}")
                    return None
            
            model = cls(
                input_size=model_data['input_size'],
                hidden_layers=model_data['hidden_layers'],
                output_size=model_data['output_size'],
                config=model_data.get('config')
            )
            
            model.weights = model_data['weights']
            model.biases = model_data['biases']
            model.training_history = model_data.get('training_history', {
                'train_loss': [],
                'train_accuracy': [],
                'val_loss': [],
                'val_accuracy': []
            })
            
            model.logger.info(f"Model loaded from {filepath}")
            return model
            
        except Exception as e:
            print(f"Error loading model from {filepath}: {e}")
            return None
    
    def get_training_history(self):
        if not hasattr(self, 'training_history') or self.training_history is None:
            self.training_history = {
                'train_loss': [],
                'train_accuracy': [],
                'val_loss': [],
                'val_accuracy': []
            }
        return self.training_history
    
    def get_history_value(self, key, default=None):
        history = self.get_training_history()
        return history.get(key, default if default is not None else [])
