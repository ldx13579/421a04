import numpy as np
import time
import os
from config import Config
from neural_network import NeuralNetwork

class Trainer:
    def __init__(self, model, config=None):
        self.model = model
        self.config = config if config else Config()
        
        self.learning_rate = self.config.LEARNING_RATE
        self.epochs = self.config.EPOCHS
        self.batch_size = self.config.BATCH_SIZE
        self.regularization = self.config.REGULARIZATION
        
        self.best_val_loss = float('inf')
        self.patience = 10
        self.patience_counter = 0
        
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              learning_rate=None, epochs=None, batch_size=None,
              verbose=True, save_best=True, early_stopping=True):
        
        if learning_rate is None:
            learning_rate = self.learning_rate
        if epochs is None:
            epochs = self.epochs
        if batch_size is None:
            batch_size = self.batch_size
        
        if X_train.ndim > 2:
            X_train = X_train.reshape(X_train.shape[0], -1)
            if X_val is not None:
                X_val = X_val.reshape(X_val.shape[0], -1)
        
        n_samples = X_train.shape[0]
        n_batches = int(np.ceil(n_samples / batch_size))
        
        if verbose:
            print(f"Starting training...")
            print(f"Training samples: {n_samples}")
            if X_val is not None:
                print(f"Validation samples: {X_val.shape[0]}")
            print(f"Epochs: {epochs}")
            print(f"Batch size: {batch_size}")
            print(f"Learning rate: {learning_rate}")
            print("-" * 50)
        
        start_time = time.time()
        
        for epoch in range(epochs):
            epoch_start_time = time.time()
            
            indices = np.random.permutation(n_samples)
            X_shuffled = X_train[indices]
            y_shuffled = y_train[indices]
            
            train_losses = []
            train_predictions = []
            train_targets = []
            
            for batch_idx in range(n_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, n_samples)
                
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]
                
                activations, z_values = self.model.forward(X_batch, training=True)
                
                batch_loss = self.model.loss_function(activations[-1], y_batch)
                
                if self.regularization > 0:
                    reg_loss = 0.5 * self.regularization * sum(
                        np.sum(np.square(w)) for w in self.model.weights
                    )
                    batch_loss += reg_loss
                
                train_losses.append(batch_loss)
                train_predictions.extend(activations[-1])
                train_targets.extend(y_batch)
                
                gradients = self.model.backward(activations, z_values, y_batch)
                
                for i in range(len(self.model.weights)):
                    self.model.weights[i] -= learning_rate * gradients['weights'][i]
                    self.model.biases[i] -= learning_rate * gradients['biases'][i]
            
            train_loss = np.mean(train_losses)
            train_accuracy = self.model.calculate_accuracy(
                np.array(train_predictions), np.array(train_targets)
            )
            
            self.model.training_history['train_loss'].append(train_loss)
            self.model.training_history['train_accuracy'].append(train_accuracy)
            
            val_loss = None
            val_accuracy = None
            
            if X_val is not None and y_val is not None:
                val_activations, _ = self.model.forward(X_val, training=False)
                val_loss = self.model.loss_function(val_activations[-1], y_val)
                
                if self.regularization > 0:
                    reg_loss = 0.5 * self.regularization * sum(
                        np.sum(np.square(w)) for w in self.model.weights
                    )
                    val_loss += reg_loss
                
                val_accuracy = self.model.calculate_accuracy(val_activations[-1], y_val)
                
                self.model.training_history['val_loss'].append(val_loss)
                self.model.training_history['val_accuracy'].append(val_accuracy)
                
                if save_best and val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    best_model_path = os.path.join(self.config.MODELS_DIR, 'best_model.pkl')
                    self.model.save_model(best_model_path)
                    self.patience_counter = 0
                elif early_stopping:
                    self.patience_counter += 1
                    if self.patience_counter >= self.patience:
                        if verbose:
                            print(f"\nEarly stopping at epoch {epoch + 1}")
                        break
            
            epoch_time = time.time() - epoch_start_time
            
            if verbose:
                if val_loss is not None:
                    print(f"Epoch {epoch + 1}/{epochs} - "
                          f"loss: {train_loss:.4f} - accuracy: {train_accuracy:.4f} - "
                          f"val_loss: {val_loss:.4f} - val_accuracy: {val_accuracy:.4f} - "
                          f"time: {epoch_time:.2f}s")
                else:
                    print(f"Epoch {epoch + 1}/{epochs} - "
                          f"loss: {train_loss:.4f} - accuracy: {train_accuracy:.4f} - "
                          f"time: {epoch_time:.2f}s")
        
        total_time = time.time() - start_time
        
        if verbose:
            print("-" * 50)
            print(f"Training completed in {total_time:.2f} seconds")
            print(f"Final training loss: {train_loss:.4f}")
            print(f"Final training accuracy: {train_accuracy:.4f}")
            if val_loss is not None:
                print(f"Final validation loss: {val_loss:.4f}")
                print(f"Final validation accuracy: {val_accuracy:.4f}")
        
        final_model_path = os.path.join(self.config.MODELS_DIR, 'final_model.pkl')
        self.model.save_model(final_model_path)
        
        return self.model.training_history
    
    def evaluate(self, X_test, y_test, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        
        if X_test.ndim > 2:
            X_test = X_test.reshape(X_test.shape[0], -1)
        
        n_samples = X_test.shape[0]
        n_batches = int(np.ceil(n_samples / batch_size))
        
        test_losses = []
        test_predictions = []
        
        for batch_idx in range(n_batches):
            start = batch_idx * batch_size
            end = min(start + batch_size, n_samples)
            
            X_batch = X_test[start:end]
            y_batch = y_test[start:end]
            
            activations, _ = self.model.forward(X_batch, training=False)
            
            batch_loss = self.model.loss_function(activations[-1], y_batch)
            test_losses.append(batch_loss)
            test_predictions.extend(activations[-1])
        
        test_loss = np.mean(test_losses)
        test_accuracy = self.model.calculate_accuracy(
            np.array(test_predictions), y_test
        )
        
        print(f"Test loss: {test_loss:.4f}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        
        return {
            'loss': test_loss,
            'accuracy': test_accuracy,
            'predictions': np.array(test_predictions)
        }
