import numpy as np
import time
import os
import threading
from queue import Queue
from config import Config
from neural_network import NeuralNetwork
from logger import LoggerMixin

class TrainingMetrics:
    def __init__(self):
        self.epoch = 0
        self.total_epochs = 0
        self.train_loss = 0.0
        self.train_accuracy = 0.0
        self.val_loss = None
        self.val_accuracy = None
        self.is_running = False
        self.is_stopped = False
        self.is_completed = False
        self.message = ""

class Trainer(LoggerMixin):
    def __init__(self, model, config=None):
        try:
            self.model = model
            self.config = config if config else Config()
            
            if self.model is None:
                self.logger.error("Model is None in Trainer initialization")
                raise ValueError("Model cannot be None")
            
            self.learning_rate = self.config.LEARNING_RATE
            self.epochs = self.config.EPOCHS
            self.batch_size = self.config.BATCH_SIZE
            self.regularization = self.config.REGULARIZATION
            
            self.best_val_loss = float('inf')
            self.patience = 10
            self.patience_counter = 0
            
            self._stop_event = threading.Event()
            self._is_training = False
            self._metrics = TrainingMetrics()
            self._progress_callback = None
            self._metrics_callback = None
            
            self.logger.info(f"Trainer initialized with learning_rate={self.learning_rate}, epochs={self.epochs}, batch_size={self.batch_size}")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize Trainer: {e}")
            raise
    
    def set_progress_callback(self, callback):
        self._progress_callback = callback
        self.logger.debug("Progress callback set")
    
    def set_metrics_callback(self, callback):
        self._metrics_callback = callback
        self.logger.debug("Metrics callback set")
    
    def _notify_progress(self, current, total, message=""):
        try:
            self._metrics.epoch = current
            self._metrics.total_epochs = total
            self._metrics.message = message
            
            if self._progress_callback:
                try:
                    self._progress_callback(current, total, message)
                except Exception as e:
                    self.logger.warning(f"Progress callback error: {e}")
                    
            if self._metrics_callback:
                try:
                    self._metrics_callback(self._metrics)
                except Exception as e:
                    self.logger.warning(f"Metrics callback error: {e}")
                    
        except Exception as e:
            self.logger.error(f"Error in _notify_progress: {e}")
    
    def _notify_metrics_update(self):
        try:
            if self._metrics_callback:
                try:
                    self._metrics_callback(self._metrics)
                except Exception as e:
                    self.logger.warning(f"Metrics update callback error: {e}")
        except Exception as e:
            self.logger.error(f"Error in _notify_metrics_update: {e}")
    
    def request_stop(self):
        self._stop_event.set()
        self._metrics.is_stopped = True
        self.logger.info("Training stop requested")
    
    def is_stopped(self):
        return self._stop_event.is_set()
    
    def is_training(self):
        return self._is_training
    
    def get_metrics(self):
        return self._metrics
    
    def train(self, X_train, y_train, X_val=None, y_val=None, 
              learning_rate=None, epochs=None, batch_size=None,
              verbose=True, save_best=True, early_stopping=True):
        
        try:
            self._is_training = True
            self._metrics.is_running = True
            self._metrics.is_stopped = False
            self._metrics.is_completed = False
            self._stop_event.clear()
            
            if learning_rate is None:
                learning_rate = self.learning_rate
            if epochs is None:
                epochs = self.epochs
            if batch_size is None:
                batch_size = self.batch_size
            
            if X_train is None or y_train is None:
                self.logger.error("Training data cannot be None")
                self._metrics.is_running = False
                return None
            
            if len(X_train) != len(y_train):
                self.logger.error(f"Training data and labels length mismatch: {len(X_train)} vs {len(y_train)}")
                self._metrics.is_running = False
                return None
            
            try:
                if X_train.ndim > 2:
                    X_train = X_train.reshape(X_train.shape[0], -1)
                    if X_val is not None:
                        X_val = X_val.reshape(X_val.shape[0], -1)
            except Exception as e:
                self.logger.error(f"Error reshaping input data: {e}")
                self._metrics.is_running = False
                return None
            
            n_samples = X_train.shape[0]
            n_batches = int(np.ceil(n_samples / batch_size))
            
            if n_batches <= 0:
                self.logger.error("Invalid batch size resulting in zero batches")
                self._metrics.is_running = False
                return None
            
            self._metrics.total_epochs = epochs
            
            if verbose:
                self.logger.info(f"Starting training...")
                self.logger.info(f"Training samples: {n_samples}")
                if X_val is not None:
                    self.logger.info(f"Validation samples: {X_val.shape[0]}")
                self.logger.info(f"Epochs: {epochs}")
                self.logger.info(f"Batch size: {batch_size}")
                self.logger.info(f"Learning rate: {learning_rate}")
                self.logger.info("-" * 50)
            
            self._notify_progress(0, epochs, "初始化训练...")
            
            start_time = time.time()
            
            for epoch in range(epochs):
                if self._stop_event.is_set():
                    self.logger.info("Training stopped by user request")
                    self._metrics.message = "训练已停止"
                    self._notify_progress(epoch + 1, epochs, "训练已停止")
                    break
                
                self._metrics.epoch = epoch + 1
                epoch_start_time = time.time()
                
                try:
                    indices = np.random.permutation(n_samples)
                    X_shuffled = X_train[indices]
                    y_shuffled = y_train[indices]
                except Exception as e:
                    self.logger.error(f"Error shuffling data: {e}")
                    continue
                
                train_losses = []
                train_predictions = []
                train_targets = []
                
                for batch_idx in range(n_batches):
                    if self._stop_event.is_set():
                        break
                    
                    try:
                        start = batch_idx * batch_size
                        end = min(start + batch_size, n_samples)
                        
                        X_batch = X_shuffled[start:end]
                        y_batch = y_shuffled[start:end]
                        
                        activations, z_values = self.model.forward(X_batch, training=True)
                        
                        if activations is None or z_values is None:
                            self.logger.warning(f"Forward pass failed for batch {batch_idx}, skipping")
                            continue
                        
                        try:
                            batch_loss = self.model.loss_function(activations[-1], y_batch)
                            
                            if self.regularization > 0:
                                try:
                                    reg_loss = 0.5 * self.regularization * sum(
                                        np.sum(np.square(w)) for w in self.model.weights
                                    )
                                    batch_loss += reg_loss
                                except Exception as e:
                                    self.logger.warning(f"Regularization calculation failed: {e}")
                            
                            if np.isnan(batch_loss) or np.isinf(batch_loss):
                                self.logger.warning(f"Invalid loss value: {batch_loss} for batch {batch_idx}")
                                continue
                            
                        except Exception as e:
                            self.logger.error(f"Error calculating loss: {e}")
                            continue
                        
                        train_losses.append(batch_loss)
                        train_predictions.extend(activations[-1])
                        train_targets.extend(y_batch)
                        
                        try:
                            gradients = self.model.backward(activations, z_values, y_batch)
                            
                            if gradients is None:
                                self.logger.warning(f"Backward pass failed for batch {batch_idx}, skipping update")
                                continue
                            
                            for i in range(len(self.model.weights)):
                                try:
                                    if gradients['weights'][i] is not None:
                                        self.model.weights[i] -= learning_rate * gradients['weights'][i]
                                    if gradients['biases'][i] is not None:
                                        self.model.biases[i] -= learning_rate * gradients['biases'][i]
                                except Exception as e:
                                    self.logger.error(f"Error updating weights for layer {i}: {e}")
                                    continue
                                    
                        except Exception as e:
                            self.logger.error(f"Error in backward pass: {e}")
                            continue
                            
                    except Exception as e:
                        self.logger.error(f"Error processing batch {batch_idx}: {e}")
                        continue
                
                if self._stop_event.is_set():
                    break
                
                if not train_losses:
                    self.logger.warning(f"No valid losses in epoch {epoch + 1}")
                    continue
                
                try:
                    train_loss = np.mean(train_losses)
                    train_accuracy = self.model.calculate_accuracy(
                        np.array(train_predictions), np.array(train_targets)
                    )
                    
                    if np.isnan(train_loss) or np.isinf(train_loss):
                        self.logger.warning(f"Invalid train loss: {train_loss}")
                        continue
                        
                except Exception as e:
                    self.logger.error(f"Error calculating training metrics: {e}")
                    continue
                
                self._metrics.train_loss = train_loss
                self._metrics.train_accuracy = train_accuracy
                
                try:
                    training_history = self.model.get_training_history()
                    training_history['train_loss'].append(train_loss)
                    training_history['train_accuracy'].append(train_accuracy)
                except Exception as e:
                    self.logger.warning(f"Error updating training history: {e}")
                
                val_loss = None
                val_accuracy = None
                
                if X_val is not None and y_val is not None and not self._stop_event.is_set():
                    try:
                        val_activations, _ = self.model.forward(X_val, training=False)
                        
                        if val_activations is None:
                            self.logger.warning("Validation forward pass failed")
                        else:
                            try:
                                val_loss = self.model.loss_function(val_activations[-1], y_val)
                                
                                if self.regularization > 0:
                                    try:
                                        reg_loss = 0.5 * self.regularization * sum(
                                            np.sum(np.square(w)) for w in self.model.weights
                                        )
                                        val_loss += reg_loss
                                    except Exception as e:
                                        self.logger.warning(f"Validation regularization failed: {e}")
                                
                                val_accuracy = self.model.calculate_accuracy(val_activations[-1], y_val)
                                
                                self._metrics.val_loss = val_loss
                                self._metrics.val_accuracy = val_accuracy
                                
                                try:
                                    training_history = self.model.get_training_history()
                                    training_history['val_loss'].append(val_loss)
                                    training_history['val_accuracy'].append(val_accuracy)
                                except Exception as e:
                                    self.logger.warning(f"Error updating validation history: {e}")
                                
                                if save_best and val_loss is not None and val_loss < self.best_val_loss:
                                    self.best_val_loss = val_loss
                                    try:
                                        best_model_path = os.path.join(self.config.MODELS_DIR, 'best_model.pkl')
                                        self.config.ensure_output_dir(best_model_path)
                                        self.model.save_model(best_model_path)
                                        self.patience_counter = 0
                                        self.logger.debug(f"Best model saved at epoch {epoch + 1}")
                                    except Exception as e:
                                        self.logger.error(f"Error saving best model: {e}")
                                elif early_stopping:
                                    self.patience_counter += 1
                                    if self.patience_counter >= self.patience:
                                        if verbose:
                                            self.logger.info(f"\nEarly stopping at epoch {epoch + 1}")
                                        self._metrics.message = f"早停机制触发，在第 {epoch + 1} 轮停止"
                                        break
                                        
                            except Exception as e:
                                self.logger.error(f"Error calculating validation metrics: {e}")
                                
                    except Exception as e:
                        self.logger.error(f"Error during validation: {e}")
                
                epoch_time = time.time() - epoch_start_time
                
                if verbose:
                    try:
                        if val_loss is not None:
                            log_msg = (f"Epoch {epoch + 1}/{epochs} - "
                                      f"loss: {train_loss:.4f} - accuracy: {train_accuracy:.4f} - "
                                      f"val_loss: {val_loss:.4f} - val_accuracy: {val_accuracy:.4f} - "
                                      f"time: {epoch_time:.2f}s")
                        else:
                            log_msg = (f"Epoch {epoch + 1}/{epochs} - "
                                      f"loss: {train_loss:.4f} - accuracy: {train_accuracy:.4f} - "
                                      f"time: {epoch_time:.2f}s")
                        self.logger.info(log_msg)
                    except Exception as e:
                        self.logger.warning(f"Error logging epoch info: {e}")
                
                self._notify_progress(epoch + 1, epochs, f"第 {epoch + 1} 轮训练完成")
                self._notify_metrics_update()
            
            if not self._stop_event.is_set():
                self._metrics.is_completed = True
                self._metrics.message = "训练完成"
                self._notify_progress(epochs, epochs, "训练完成")
            
            total_time = time.time() - start_time
            
            if verbose and not self._stop_event.is_set():
                try:
                    self.logger.info("-" * 50)
                    self.logger.info(f"Training completed in {total_time:.2f} seconds")
                    training_history = self.model.get_training_history()
                    train_loss_list = self.model.get_history_value('train_loss')
                    if train_loss_list:
                        final_train_loss = train_loss_list[-1]
                        final_train_acc = self.model.get_history_value('train_accuracy')[-1]
                        self.logger.info(f"Final training loss: {final_train_loss:.4f}")
                        self.logger.info(f"Final training accuracy: {final_train_acc:.4f}")
                        val_loss_list = self.model.get_history_value('val_loss')
                        if val_loss_list:
                            final_val_loss = val_loss_list[-1]
                            final_val_acc = self.model.get_history_value('val_accuracy')[-1]
                            self.logger.info(f"Final validation loss: {final_val_loss:.4f}")
                            self.logger.info(f"Final validation accuracy: {final_val_acc:.4f}")
                except Exception as e:
                    self.logger.warning(f"Error logging final results: {e}")
            
            try:
                final_model_path = os.path.join(self.config.MODELS_DIR, 'final_model.pkl')
                self.config.ensure_output_dir(final_model_path)
                self.model.save_model(final_model_path)
            except Exception as e:
                self.logger.error(f"Error saving final model: {e}")
            
            self._is_training = False
            self._metrics.is_running = False
            return self.model.get_training_history()
            
        except Exception as e:
            self.logger.error(f"Training failed: {e}")
            self._is_training = False
            self._metrics.is_running = False
            self._metrics.message = f"训练失败: {str(e)}"
            return None
    
    def stop_training(self):
        self.request_stop()
    
    def evaluate(self, X_test, y_test, batch_size=None):
        try:
            if batch_size is None:
                batch_size = self.batch_size
            
            if X_test is None or y_test is None:
                self.logger.error("Test data cannot be None")
                return None
            
            if len(X_test) != len(y_test):
                self.logger.error(f"Test data and labels length mismatch: {len(X_test)} vs {len(y_test)}")
                return None
            
            try:
                if X_test.ndim > 2:
                    X_test = X_test.reshape(X_test.shape[0], -1)
            except Exception as e:
                self.logger.error(f"Error reshaping test data: {e}")
                return None
            
            n_samples = X_test.shape[0]
            n_batches = int(np.ceil(n_samples / batch_size))
            
            if n_batches <= 0:
                self.logger.error("Invalid batch size for evaluation")
                return None
            
            test_losses = []
            test_predictions = []
            
            for batch_idx in range(n_batches):
                try:
                    start = batch_idx * batch_size
                    end = min(start + batch_size, n_samples)
                    
                    X_batch = X_test[start:end]
                    y_batch = y_test[start:end]
                    
                    activations, _ = self.model.forward(X_batch, training=False)
                    
                    if activations is None:
                        self.logger.warning(f"Forward pass failed for evaluation batch {batch_idx}")
                        continue
                    
                    try:
                        batch_loss = self.model.loss_function(activations[-1], y_batch)
                        test_losses.append(batch_loss)
                        test_predictions.extend(activations[-1])
                    except Exception as e:
                        self.logger.error(f"Error calculating evaluation loss: {e}")
                        continue
                        
                except Exception as e:
                    self.logger.error(f"Error processing evaluation batch {batch_idx}: {e}")
                    continue
            
            if not test_losses:
                self.logger.error("No valid evaluation results")
                return None
            
            try:
                test_loss = np.mean(test_losses)
                test_accuracy = self.model.calculate_accuracy(
                    np.array(test_predictions), y_test
                )
                
                self.logger.info(f"Test loss: {test_loss:.4f}")
                self.logger.info(f"Test accuracy: {test_accuracy:.4f}")
                
                return {
                    'loss': test_loss,
                    'accuracy': test_accuracy,
                    'predictions': np.array(test_predictions)
                }
                
            except Exception as e:
                self.logger.error(f"Error calculating evaluation metrics: {e}")
                return None
                
        except Exception as e:
            self.logger.error(f"Evaluation failed: {e}")
            return None
