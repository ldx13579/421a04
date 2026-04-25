import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import os
from config import Config
from logger import LoggerMixin

class NetworkVisualizer(LoggerMixin):
    def __init__(self, config=None):
        try:
            self.config = config if config else Config()
            self.logger.info("NetworkVisualizer initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize NetworkVisualizer: {e}")
            raise
    
    def draw_network_topology(self, input_size, hidden_layers, output_size, 
                               save_path=None, show=True, title=None):
        try:
            if input_size <= 0:
                self.logger.error(f"Invalid input_size: {input_size}")
                return None
            
            if output_size <= 0:
                self.logger.error(f"Invalid output_size: {output_size}")
                return None
            
            if hidden_layers is None:
                hidden_layers = []
            elif not isinstance(hidden_layers, (list, tuple)):
                hidden_layers = [hidden_layers]
            
            hidden_layers = [int(h) for h in hidden_layers if h > 0]
            
            layer_sizes = [input_size] + hidden_layers + [output_size]
            n_layers = len(layer_sizes)
            
            self.logger.info(f"Drawing network topology: {layer_sizes}")
            
            fig, ax = plt.subplots(figsize=(12, 8))
            ax.set_aspect('equal')
            ax.axis('off')
            
            if title is None:
                title = "神经网络拓扑结构"
            ax.set_title(title, fontsize=16, fontweight='bold', pad=20)
            
            max_nodes = max(layer_sizes)
            layer_spacing = 1.0 / (n_layers + 1)
            node_radius = min(0.03, 0.4 / max_nodes)
            
            colors = ['#4A90D9', '#56B4E9', '#00BFFF', '#1E90FF', '#4169E1']
            
            layer_positions = []
            for layer_idx, n_nodes in enumerate(layer_sizes):
                x = layer_spacing * (layer_idx + 1)
                
                node_spacing = 0.8 / max(n_nodes, 1)
                start_y = 0.5 - (n_nodes - 1) * node_spacing / 2
                
                positions = []
                for node_idx in range(n_nodes):
                    y = start_y + node_idx * node_spacing
                    positions.append((x, y))
                    
                    color_idx = min(layer_idx, len(colors) - 1)
                    circle = plt.Circle((x, y), node_radius, 
                                       facecolor=colors[color_idx],
                                       edgecolor='#333333',
                                       linewidth=1.5,
                                       alpha=0.9,
                                       zorder=3)
                    ax.add_artist(circle)
                    
                    if n_nodes <= 20:
                        ax.annotate(str(node_idx + 1),
                                   (x, y),
                                   fontsize=8,
                                   ha='center',
                                   va='center',
                                   color='white',
                                   fontweight='bold',
                                   zorder=4)
                
                layer_positions.append(positions)
            
            for layer_idx in range(n_layers - 1):
                current_positions = layer_positions[layer_idx]
                next_positions = layer_positions[layer_idx + 1]
                
                for i, (x1, y1) in enumerate(current_positions):
                    for j, (x2, y2) in enumerate(next_positions):
                        ax.plot([x1, x2], [y1, y2], 
                               color='#999999', 
                               linewidth=0.5, 
                               alpha=0.3,
                               zorder=1)
            
            layer_labels = ['输入层']
            for i in range(len(hidden_layers)):
                layer_labels.append(f'隐藏层 {i + 1}')
            layer_labels.append('输出层')
            
            for layer_idx, (label, size) in enumerate(zip(layer_labels, layer_sizes)):
                x = layer_spacing * (layer_idx + 1)
                ax.annotate(f'{label}\n({size} 神经元)',
                           (x, 0.95),
                           fontsize=10,
                           ha='center',
                           va='top',
                           fontweight='bold',
                           color='#444444',
                           zorder=5)
            
            info_text = f"网络结构: {input_size} → "
            info_text += " → ".join(str(h) for h in hidden_layers)
            info_text += f" → {output_size}"
            
            ax.annotate(info_text,
                       (0.5, 0.02),
                       fontsize=11,
                       ha='center',
                       va='bottom',
                       color='#666666',
                       bbox=dict(boxstyle='round,pad=0.3', 
                                facecolor='#F0F8FF', 
                                edgecolor='#4A90D9',
                                alpha=0.8),
                       zorder=5)
            
            plt.tight_layout()
            
            if save_path:
                try:
                    self.config.ensure_output_dir(save_path)
                    plt.savefig(save_path, dpi=150, bbox_inches='tight', 
                               facecolor='white', edgecolor='none')
                    self.logger.info(f"Network topology saved to: {save_path}")
                except Exception as e:
                    self.logger.error(f"Failed to save network topology: {e}")
            
            if show:
                plt.show()
            else:
                plt.close(fig)
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Failed to draw network topology: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
            return None
    
    def draw_training_history(self, training_history, save_path=None, show=True):
        try:
            if training_history is None:
                self.logger.error("Training history is None")
                return None
            
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            train_loss = training_history.get('train_loss', [])
            val_loss = training_history.get('val_loss', [])
            train_acc = training_history.get('train_accuracy', [])
            val_acc = training_history.get('val_accuracy', [])
            
            epochs = range(1, len(train_loss) + 1)
            
            ax1 = axes[0]
            ax1.plot(epochs, train_loss, 'b-o', label='训练损失', linewidth=2, markersize=4)
            if val_loss and len(val_loss) == len(train_loss):
                ax1.plot(epochs, val_loss, 'r-s', label='验证损失', linewidth=2, markersize=4)
            ax1.set_title('训练过程 - 损失曲线', fontsize=14, fontweight='bold')
            ax1.set_xlabel('迭代次数', fontsize=12)
            ax1.set_ylabel('损失值', fontsize=12)
            ax1.legend(fontsize=11)
            ax1.grid(True, alpha=0.3, linestyle='--')
            ax1.set_facecolor('#FAFAFA')
            
            ax2 = axes[1]
            ax2.plot(epochs, train_acc, 'b-o', label='训练准确率', linewidth=2, markersize=4)
            if val_acc and len(val_acc) == len(train_acc):
                ax2.plot(epochs, val_acc, 'r-s', label='验证准确率', linewidth=2, markersize=4)
            ax2.set_title('训练过程 - 准确率曲线', fontsize=14, fontweight='bold')
            ax2.set_xlabel('迭代次数', fontsize=12)
            ax2.set_ylabel('准确率', fontsize=12)
            ax2.legend(fontsize=11)
            ax2.grid(True, alpha=0.3, linestyle='--')
            ax2.set_facecolor('#FAFAFA')
            
            overfit_text = ""
            if val_loss and len(val_loss) >= 5:
                recent_val = val_loss[-5:]
                if all(recent_val[i] <= recent_val[i + 1] for i in range(len(recent_val) - 1)):
                    if train_loss[-1] < train_loss[-5]:
                        overfit_text = "⚠ 警告: 验证损失开始上升，可能出现过拟合"
            
            if overfit_text:
                fig.text(0.5, 0.01, overfit_text, fontsize=11, color='#FF6B6B',
                        ha='center', fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.3', facecolor='#FFE5E5', edgecolor='#FF6B6B'))
            
            plt.tight_layout()
            
            if save_path:
                try:
                    self.config.ensure_output_dir(save_path)
                    plt.savefig(save_path, dpi=150, bbox_inches='tight',
                               facecolor='white', edgecolor='none')
                    self.logger.info(f"Training history plot saved to: {save_path}")
                except Exception as e:
                    self.logger.error(f"Failed to save training history plot: {e}")
            
            if show:
                plt.show()
            else:
                plt.close(fig)
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Failed to draw training history: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
            return None
    
    def draw_comparison_chart(self, train_metrics, val_metrics=None, 
                               metric_name='指标', save_path=None, show=True):
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            x = np.arange(len(train_metrics))
            width = 0.35
            
            bars1 = ax.bar(x - width/2, train_metrics, width, 
                          label='训练集', color='#4A90D9', alpha=0.8)
            
            if val_metrics and len(val_metrics) == len(train_metrics):
                bars2 = ax.bar(x + width/2, val_metrics, width,
                              label='验证集', color='#56B4E9', alpha=0.8)
            
            ax.set_xlabel('类别', fontsize=12)
            ax.set_ylabel(metric_name, fontsize=12)
            ax.set_title(f'{metric_name} 对比', fontsize=14, fontweight='bold')
            ax.set_xticks(x)
            ax.set_xticklabels([f'C{i+1}' for i in range(len(train_metrics))], rotation=45)
            ax.legend(fontsize=11)
            ax.grid(True, alpha=0.3, linestyle='--', axis='y')
            
            for bars in [bars1] + ([bars2] if val_metrics else []):
                for bar in bars:
                    height = bar.get_height()
                    ax.annotate(f'{height:.4f}',
                               xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3),
                               textcoords="offset points",
                               ha='center', va='bottom', fontsize=8)
            
            plt.tight_layout()
            
            if save_path:
                try:
                    self.config.ensure_output_dir(save_path)
                    plt.savefig(save_path, dpi=150, bbox_inches='tight')
                    self.logger.info(f"Comparison chart saved to: {save_path}")
                except Exception as e:
                    self.logger.error(f"Failed to save comparison chart: {e}")
            
            if show:
                plt.show()
            else:
                plt.close(fig)
            
            return fig
            
        except Exception as e:
            self.logger.error(f"Failed to draw comparison chart: {e}")
            return None
    
    def visualize_model(self, model, save_dir=None, show=True):
        try:
            if model is None:
                self.logger.error("Model is None")
                return None
            
            input_size = model.input_size
            hidden_layers = model.hidden_layers
            output_size = model.output_size
            
            if save_dir is None:
                save_dir = os.path.join(self.config.OUTPUT_DIR, 'visualization')
            
            topology_path = os.path.join(save_dir, 'network_topology.png')
            self.draw_network_topology(input_size, hidden_layers, output_size,
                                       save_path=topology_path, show=show)
            
            history_path = None
            if hasattr(model, 'get_training_history'):
                history = model.get_training_history()
            else:
                history = getattr(model, 'training_history', None)
            
            if history and history.get('train_loss'):
                history_path = os.path.join(save_dir, 'training_history.png')
                self.draw_training_history(history,
                                           save_path=history_path, show=show)
            
            return {
                'topology_path': topology_path,
                'history_path': history_path
            }
            
        except Exception as e:
            self.logger.error(f"Failed to visualize model: {e}")
            return None
