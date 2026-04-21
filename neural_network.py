import numpy as np
import pickle
import os
from config import Config

class ActivationFunctions:
    @staticmethod
    def sigmoid(z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))
    
    @staticmethod
    def sigmoid_derivative(z):
        s = ActivationFunctions.sigmoid(z)
        return s * (1 - s)
    
    @staticmethod
    def relu(z):
        return np.maximum(0, z)
    
    @staticmethod
    def relu_derivative(z):
        return np.where(z > 0, 1, 0)
    
    @staticmethod
    def tanh(z):
        return np.tanh(z)
    
    @staticmethod
    def tanh_derivative(z):
        return 1.0 - np.square(np.tanh(z))
    
    @staticmethod
    def softmax(z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)
    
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
        epsilon = 1e-10
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))
    
    @staticmethod
    def cross_entropy_derivative(y_pred, y_true):
        return y_pred - y_true
    
    @staticmethod
    def mean_squared_error(y_pred, y_true):
        return np.mean(np.square(y_pred - y_true))
    
    @staticmethod
    def mean_squared_error_derivative(y_pred, y_true):
        return 2 * (y_pred - y_true) / y_pred.shape[0]

class NeuralNetwork:
    def __init__(self, input_size, hidden_layers, output_size, config=None):
        self.config = config if config else Config()
        self.input_size = input_size
        self.hidden_layers = hidden_layers if hidden_layers else self.config.HIDDEN_LAYERS
        self.output_size = output_size
        self.random_seed = self.config.RANDOM_SEED
        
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
    
    def _initialize_weights(self):
        layer_sizes = [self.input_size] + self.hidden_layers + [self.output_size]
        
        for i in range(len(layer_sizes) - 1):
            fan_in = layer_sizes[i]
            fan_out = layer_sizes[i + 1]
            
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            weight = np.random.uniform(-limit, limit, (fan_in, fan_out))
            bias = np.zeros((1, fan_out))
            
            self.weights.append(weight)
            self.biases.append(bias)
    
    def forward(self, X, training=True):
        activations = [X]
        z_values = []
        
        for i in range(len(self.weights) - 1):
            z = np.dot(activations[-1], self.weights[i]) + self.biases[i]
            z_values.append(z)
            a = self.activation(z)
            
            if training and self.config.DROPOUT_RATE > 0:
                dropout_mask = (np.random.rand(*a.shape) > self.config.DROPOUT_RATE).astype(float)
                a *= dropout_mask
                a /= (1 - self.config.DROPOUT_RATE)
            
            activations.append(a)
        
        z_output = np.dot(activations[-1], self.weights[-1]) + self.biases[-1]
        z_values.append(z_output)
        output = self.output_activation(z_output)
        activations.append(output)
        
        return activations, z_values
    
    def backward(self, activations, z_values, y_true):
        m = y_true.shape[0]
        gradients = {
            'weights': [],
            'biases': []
        }
        
        delta = self.loss_derivative(activations[-1], y_true)
        
        for i in range(len(self.weights) - 1, -1, -1):
            dW = np.dot(activations[i].T, delta) / m
            
            if self.config.REGULARIZATION > 0:
                dW += self.config.REGULARIZATION * self.weights[i]
            
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            gradients['weights'].insert(0, dW)
            gradients['biases'].insert(0, db)
            
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.activation_derivative(z_values[i - 1])
        
        return gradients
    
    def predict(self, X):
        if X.ndim == 1:
            X = X.reshape(1, -1)
        elif X.ndim > 2:
            X = X.reshape(X.shape[0], -1)
        
        activations, _ = self.forward(X, training=False)
        return activations[-1]
    
    def predict_classes(self, X):
        predictions = self.predict(X)
        return np.argmax(predictions, axis=1)
    
    def calculate_accuracy(self, y_pred, y_true):
        if y_true.ndim > 1 and y_true.shape[1] > 1:
            y_true_classes = np.argmax(y_true, axis=1)
        else:
            y_true_classes = y_true
        
        y_pred_classes = np.argmax(y_pred, axis=1)
        return np.mean(y_pred_classes == y_true_classes)
    
    def save_model(self, filepath):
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
        
        print(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath):
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        model = cls(
            input_size=model_data['input_size'],
            hidden_layers=model_data['hidden_layers'],
            output_size=model_data['output_size'],
            config=model_data.get('config')
        )
        
        model.weights = model_data['weights']
        model.biases = model_data['biases']
        model.training_history = model_data['training_history']
        
        print(f"Model loaded from {filepath}")
        return model
