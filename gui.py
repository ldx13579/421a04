import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import os
import threading
import queue
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from config import Config
from data_loader import DataLoader
from data_augmentation import DataAugmentation
from neural_network import NeuralNetwork
from trainer import Trainer, TrainingMetrics
from inference import InferenceEngine
from visualization import NetworkVisualizer
from logger import get_logger

class TrainingThread(threading.Thread):
    def __init__(self, trainer, X_train, y_train, X_val, y_val, 
                 learning_rate, epochs, batch_size,
                 progress_queue, metrics_queue, result_queue):
        super().__init__(daemon=True)
        self.trainer = trainer
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.progress_queue = progress_queue
        self.metrics_queue = metrics_queue
        self.result_queue = result_queue
        self.logger = get_logger('TrainingThread')
        
    def run(self):
        try:
            self.logger.info("Training thread started")
            
            def progress_callback(current, total, message=""):
                try:
                    self.progress_queue.put(('progress', current, total, message))
                except Exception as e:
                    self.logger.warning(f"Progress callback error: {e}")
            
            def metrics_callback(metrics):
                try:
                    metrics_copy = {
                        'epoch': metrics.epoch,
                        'total_epochs': metrics.total_epochs,
                        'train_loss': metrics.train_loss,
                        'train_accuracy': metrics.train_accuracy,
                        'val_loss': metrics.val_loss,
                        'val_accuracy': metrics.val_accuracy,
                        'is_running': metrics.is_running,
                        'is_stopped': metrics.is_stopped,
                        'is_completed': metrics.is_completed,
                        'message': metrics.message
                    }
                    self.metrics_queue.put(metrics_copy)
                except Exception as e:
                    self.logger.warning(f"Metrics callback error: {e}")
            
            self.trainer.set_progress_callback(progress_callback)
            self.trainer.set_metrics_callback(metrics_callback)
            
            history = self.trainer.train(
                self.X_train, self.y_train,
                self.X_val, self.y_val,
                learning_rate=self.learning_rate,
                epochs=self.epochs,
                batch_size=self.batch_size,
                verbose=True,
                save_best=True,
                early_stopping=True
            )
            
            self.result_queue.put(('success', history, self.trainer.model))
            self.logger.info("Training thread completed successfully")
            
        except Exception as e:
            self.logger.error(f"Training thread error: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
            self.result_queue.put(('error', str(e), None))

class BatchInferenceThread(threading.Thread):
    def __init__(self, inference_engine, image_paths, 
                 progress_queue, result_queue):
        super().__init__(daemon=True)
        self.inference_engine = inference_engine
        self.image_paths = image_paths
        self.progress_queue = progress_queue
        self.result_queue = result_queue
        self._stop_event = threading.Event()
        self.logger = get_logger('BatchInferenceThread')
        
    def stop(self):
        self._stop_event.set()
        
    def is_stopped(self):
        return self._stop_event.is_set()
        
    def run(self):
        try:
            self.logger.info("Batch inference thread started")
            results = []
            
            total = len(self.image_paths)
            for i, image_path in enumerate(self.image_paths):
                if self._stop_event.is_set():
                    self.logger.info("Batch inference stopped by user")
                    break
                
                try:
                    result = self.inference_engine.predict_single(image_path, return_probs=True)
                    if result:
                        result['filename'] = os.path.basename(image_path)
                        result['filepath'] = image_path
                        results.append(result)
                except Exception as e:
                    self.logger.warning(f"Error processing {image_path}: {e}")
                
                if i % 10 == 0 or i == total - 1:
                    self.progress_queue.put(('progress', i + 1, total, f"处理中: {i + 1}/{total}"))
            
            self.result_queue.put(('success', results))
            self.logger.info(f"Batch inference completed: {len(results)} results")
            
        except Exception as e:
            self.logger.error(f"Batch inference thread error: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
            self.result_queue.put(('error', str(e)))

class TrafficSignRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("交通标志识别系统 v2.0")
        self.root.geometry("1400x900")
        self.root.resizable(True, True)
        
        self.config = Config()
        self.config.create_dirs()
        
        self.logger = get_logger('GUI')
        self.visualizer = NetworkVisualizer(self.config)
        
        self.data_loader = DataLoader(self.config)
        self.data_augmentation = DataAugmentation(self.config)
        self.model = None
        self.trainer = None
        self.inference_engine = None
        self.class_names = None
        self.dataset = None
        
        self.current_image = None
        self.current_image_path = None
        
        self.training_thread = None
        self.batch_inference_thread = None
        
        self.progress_queue = queue.Queue()
        self.metrics_queue = queue.Queue()
        self.result_queue = queue.Queue()
        
        self.train_loss_history = []
        self.train_acc_history = []
        self.val_loss_history = []
        self.val_acc_history = []
        
        self._create_menu()
        self._create_main_layout()
        self._create_status_bar()
        
        self._start_polling()
        
        self._update_status("系统就绪，准备开始...")
        self.logger.info("Application initialized successfully")
    
    def _get_safe_training_history(self):
        if self.model is None:
            return {
                'train_loss': [],
                'train_accuracy': [],
                'val_loss': [],
                'val_accuracy': []
            }
        
        if hasattr(self.model, 'get_training_history'):
            return self.model.get_training_history()
        
        if hasattr(self.model, 'training_history') and self.model.training_history is not None:
            return self.model.training_history
        
        return {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
    
    def _create_menu(self):
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        
        file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="文件", menu=file_menu)
        file_menu.add_command(label="加载数据集", command=self._load_dataset)
        file_menu.add_separator()
        file_menu.add_command(label="加载模型", command=self._load_model)
        file_menu.add_command(label="保存模型", command=self._save_model)
        file_menu.add_separator()
        file_menu.add_command(label="导出网络拓扑图", command=self._export_network_topology)
        file_menu.add_command(label="导出训练历史图", command=self._export_training_history)
        file_menu.add_separator()
        file_menu.add_command(label="退出", command=self._on_close)
        
        train_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="训练", menu=train_menu)
        train_menu.add_command(label="配置训练参数", command=self._open_train_config)
        train_menu.add_command(label="开始训练", command=self._start_training)
        train_menu.add_command(label="停止训练", command=self._stop_training)
        
        inference_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="识别", menu=inference_menu)
        inference_menu.add_command(label="单张图像识别", command=self._single_image_inference)
        inference_menu.add_command(label="批量图像识别", command=self._batch_image_inference)
        
        view_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="视图", menu=view_menu)
        view_menu.add_command(label="显示网络结构", command=self._show_network_structure)
        view_menu.add_command(label="刷新可视化", command=self._refresh_visualization)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="关于", command=self._show_about)
    
    def _create_main_layout(self):
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        left_frame = ttk.Frame(main_paned, width=450)
        main_paned.add(left_frame, weight=1)
        
        right_frame = ttk.Frame(main_paned)
        main_paned.add(right_frame, weight=2)
        
        self._create_left_panel(left_frame)
        self._create_right_panel(right_frame)
    
    def _create_left_panel(self, parent):
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        image_tab = ttk.Frame(notebook)
        notebook.add(image_tab, text="图像显示")
        self._create_image_display(image_tab)
        
        data_tab = ttk.Frame(notebook)
        notebook.add(data_tab, text="数据集信息")
        self._create_data_info(data_tab)
        
        network_tab = ttk.Frame(notebook)
        notebook.add(network_tab, text="网络结构")
        self._create_network_display(network_tab)
        
        config_tab = ttk.Frame(notebook)
        notebook.add(config_tab, text="配置参数")
        self._create_config_display(config_tab)
    
    def _create_image_display(self, parent):
        image_frame = ttk.LabelFrame(parent, text="图像预览", padding=10)
        image_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.image_label = ttk.Label(image_frame, text="请加载图像")
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        button_frame = ttk.Frame(image_frame)
        button_frame.pack(fill=tk.X, pady=10)
        
        ttk.Button(button_frame, text="选择图像", command=self._select_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="识别图像", command=self._recognize_image).pack(side=tk.LEFT, padx=5)
        
        result_frame = ttk.LabelFrame(parent, text="识别结果", padding=10)
        result_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.result_text = tk.Text(result_frame, height=10, wrap=tk.WORD, state=tk.DISABLED)
        self.result_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_data_info(self, parent):
        info_frame = ttk.LabelFrame(parent, text="数据集统计", padding=10)
        info_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.data_info_text = tk.Text(info_frame, height=18, wrap=tk.WORD, state=tk.DISABLED)
        self.data_info_text.pack(fill=tk.BOTH, expand=True)
        
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(button_frame, text="加载数据集", command=self._load_dataset).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="查看样本", command=self._view_samples).pack(side=tk.LEFT, padx=5)
    
    def _create_network_display(self, parent):
        info_frame = ttk.LabelFrame(parent, text="网络结构信息", padding=10)
        info_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.network_info_text = tk.Text(info_frame, height=15, wrap=tk.WORD, state=tk.DISABLED)
        self.network_info_text.pack(fill=tk.BOTH, expand=True)
        
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(button_frame, text="显示拓扑图", command=self._show_network_structure).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="导出拓扑图", command=self._export_network_topology).pack(side=tk.LEFT, padx=5)
        
        self._update_network_info()
    
    def _create_config_display(self, parent):
        config_frame = ttk.LabelFrame(parent, text="当前配置", padding=10)
        config_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.config_text = tk.Text(config_frame, height=22, wrap=tk.WORD, state=tk.DISABLED)
        self.config_text.pack(fill=tk.BOTH, expand=True)
        
        self._update_config_display()
    
    def _create_right_panel(self, parent):
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        train_tab = ttk.Frame(notebook)
        notebook.add(train_tab, text="训练过程")
        self._create_training_panel(train_tab)
        
        realtime_tab = ttk.Frame(notebook)
        notebook.add(realtime_tab, text="实时看板")
        self._create_realtime_dashboard(realtime_tab)
        
        visualize_tab = ttk.Frame(notebook)
        notebook.add(visualize_tab, text="可视化")
        self._create_visualization_panel(visualize_tab)
        
        batch_tab = ttk.Frame(notebook)
        notebook.add(batch_tab, text="批量识别")
        self._create_batch_panel(batch_tab)
    
    def _create_training_panel(self, parent):
        control_frame = ttk.LabelFrame(parent, text="训练控制", padding=10)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        param_frame = ttk.Frame(control_frame)
        param_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(param_frame, text="学习率:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.lr_entry = ttk.Entry(param_frame, width=10)
        self.lr_entry.insert(0, str(self.config.LEARNING_RATE))
        self.lr_entry.grid(row=0, column=1, sticky=tk.W, padx=5, pady=2)
        
        ttk.Label(param_frame, text="迭代次数:").grid(row=0, column=2, sticky=tk.W, padx=5, pady=2)
        self.epochs_entry = ttk.Entry(param_frame, width=10)
        self.epochs_entry.insert(0, str(self.config.EPOCHS))
        self.epochs_entry.grid(row=0, column=3, sticky=tk.W, padx=5, pady=2)
        
        ttk.Label(param_frame, text="批次大小:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        self.batch_entry = ttk.Entry(param_frame, width=10)
        self.batch_entry.insert(0, str(self.config.BATCH_SIZE))
        self.batch_entry.grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)
        
        self.train_button = ttk.Button(param_frame, text="开始训练", command=self._start_training)
        self.train_button.grid(row=1, column=2, padx=5, pady=2)
        
        self.stop_button = ttk.Button(param_frame, text="停止训练", command=self._stop_training, state=tk.DISABLED)
        self.stop_button.grid(row=1, column=3, padx=5, pady=2)
        
        status_frame = ttk.LabelFrame(parent, text="训练状态", padding=10)
        status_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.current_status_label = ttk.Label(status_frame, text="当前状态: 就绪", font=('Arial', 10, 'bold'))
        self.current_status_label.pack(anchor=tk.W)
        
        self.epoch_label = ttk.Label(status_frame, text="迭代: 0/0")
        self.epoch_label.pack(anchor=tk.W)
        
        self.loss_label = ttk.Label(status_frame, text="训练损失: -- | 验证损失: --")
        self.loss_label.pack(anchor=tk.W)
        
        self.acc_label = ttk.Label(status_frame, text="训练准确率: -- | 验证准确率: --")
        self.acc_label.pack(anchor=tk.W)
        
        progress_frame = ttk.LabelFrame(parent, text="训练进度", padding=10)
        progress_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, padx=5, pady=5)
        
        self.progress_label = ttk.Label(progress_frame, text="训练进度: 0%")
        self.progress_label.pack()
        
        log_frame = ttk.LabelFrame(parent, text="训练日志", padding=10)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.log_text = tk.Text(log_frame, height=12, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(self.log_text, command=self.log_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scrollbar.set)
    
    def _create_realtime_dashboard(self, parent):
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(control_frame, text="实时训练监控看板", font=('Arial', 12, 'bold')).pack(side=tk.LEFT, padx=5)
        
        self.overfit_warning_label = ttk.Label(control_frame, text="", foreground='#FF6B6B', font=('Arial', 10, 'bold'))
        self.overfit_warning_label.pack(side=tk.RIGHT, padx=20)
        
        graph_frame = ttk.Frame(parent)
        graph_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.realtime_fig = Figure(figsize=(10, 7), dpi=100)
        
        self.ax_loss = self.realtime_fig.add_subplot(211)
        self.ax_acc = self.realtime_fig.add_subplot(212)
        
        self.realtime_fig.suptitle('实时训练监控', fontsize=14, fontweight='bold')
        
        self.realtime_canvas = FigureCanvasTkAgg(self.realtime_fig, master=graph_frame)
        self.realtime_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self._init_realtime_plots()
    
    def _init_realtime_plots(self):
        self.ax_loss.clear()
        self.ax_acc.clear()
        
        self.ax_loss.set_title('损失曲线', fontsize=11)
        self.ax_loss.set_xlabel('迭代次数', fontsize=9)
        self.ax_loss.set_ylabel('损失值', fontsize=9)
        self.ax_loss.grid(True, alpha=0.3, linestyle='--')
        
        self.ax_acc.set_title('准确率曲线', fontsize=11)
        self.ax_acc.set_xlabel('迭代次数', fontsize=9)
        self.ax_acc.set_ylabel('准确率', fontsize=9)
        self.ax_acc.grid(True, alpha=0.3, linestyle='--')
        
        self.realtime_canvas.draw()
    
    def _create_visualization_panel(self, parent):
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(control_frame, text="绘制损失曲线", command=self._plot_loss).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="绘制准确率曲线", command=self._plot_accuracy).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="数据增强预览", command=self._preview_augmentation).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="刷新", command=self._refresh_visualization).pack(side=tk.LEFT, padx=5)
        
        plot_frame = ttk.LabelFrame(parent, text="图表显示", padding=10)
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.fig, self.ax = plt.subplots(figsize=(8, 4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def _create_batch_panel(self, parent):
        control_frame = ttk.LabelFrame(parent, text="批量识别控制", padding=10)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.batch_select_button = ttk.Button(control_frame, text="选择文件夹", command=self._select_batch_folder)
        self.batch_select_button.pack(side=tk.LEFT, padx=5)
        
        self.batch_start_button = ttk.Button(control_frame, text="开始批量识别", command=self._start_batch_inference)
        self.batch_start_button.pack(side=tk.LEFT, padx=5)
        
        self.batch_stop_button = ttk.Button(control_frame, text="停止", command=self._stop_batch_inference, state=tk.DISABLED)
        self.batch_stop_button.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(control_frame, text="导出结果", command=self._export_results).pack(side=tk.LEFT, padx=5)
        
        self.batch_folder_label = ttk.Label(control_frame, text="未选择文件夹")
        self.batch_folder_label.pack(side=tk.LEFT, padx=20)
        
        progress_frame = ttk.Frame(parent)
        progress_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.batch_progress_var = tk.DoubleVar()
        self.batch_progress_bar = ttk.Progressbar(progress_frame, variable=self.batch_progress_var, maximum=100)
        self.batch_progress_bar.pack(fill=tk.X, padx=5, pady=5)
        
        self.batch_progress_label = ttk.Label(progress_frame, text="批量识别进度: 0%")
        self.batch_progress_label.pack()
        
        result_frame = ttk.LabelFrame(parent, text="批量识别结果", padding=10)
        result_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        columns = ("序号", "文件名", "预测类别", "置信度")
        self.result_tree = ttk.Treeview(result_frame, columns=columns, show="headings")
        
        for col in columns:
            self.result_tree.heading(col, text=col)
            self.result_tree.column(col, width=100)
        
        scrollbar_y = ttk.Scrollbar(result_frame, orient=tk.VERTICAL, command=self.result_tree.yview)
        scrollbar_x = ttk.Scrollbar(result_frame, orient=tk.HORIZONTAL, command=self.result_tree.xview)
        
        self.result_tree.config(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)
        
        self.result_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
    
    def _create_status_bar(self):
        self.status_var = tk.StringVar()
        self.status_var.set("就绪")
        status_bar = ttk.Label(self.root, textvariable=self.status_var, relief=tk.SUNKEN, anchor=tk.W)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)
    
    def _start_polling(self):
        self._poll_queues()
        self.root.after(100, self._start_polling)
    
    def _poll_queues(self):
        try:
            while not self.progress_queue.empty():
                msg = self.progress_queue.get_nowait()
                if msg[0] == 'progress':
                    self._update_progress(msg[1], msg[2], msg[3])
        except Exception as e:
            self.logger.warning(f"Progress queue polling error: {e}")
        
        try:
            while not self.metrics_queue.empty():
                metrics = self.metrics_queue.get_nowait()
                self._update_metrics(metrics)
        except Exception as e:
            self.logger.warning(f"Metrics queue polling error: {e}")
        
        try:
            while not self.result_queue.empty():
                result = self.result_queue.get_nowait()
                self._handle_training_result(result)
        except Exception as e:
            self.logger.warning(f"Result queue polling error: {e}")
    
    def _update_progress(self, current, total, message):
        try:
            if total > 0:
                progress = (current / total) * 100
                self.progress_var.set(progress)
                self.progress_label.config(text=f"训练进度: {progress:.1f}% ({current}/{total})")
                self._update_status(message)
        except Exception as e:
            self.logger.warning(f"Progress update error: {e}")
    
    def _update_metrics(self, metrics):
        try:
            epoch = metrics.get('epoch', 0)
            total_epochs = metrics.get('total_epochs', 0)
            train_loss = metrics.get('train_loss', 0)
            train_acc = metrics.get('train_accuracy', 0)
            val_loss = metrics.get('val_loss')
            val_acc = metrics.get('val_accuracy')
            
            self.train_loss_history.append(train_loss)
            self.train_acc_history.append(train_acc)
            if val_loss is not None:
                self.val_loss_history.append(val_loss)
            if val_acc is not None:
                self.val_acc_history.append(val_acc)
            
            self.epoch_label.config(text=f"迭代: {epoch}/{total_epochs}")
            
            val_loss_str = f"{val_loss:.4f}" if val_loss is not None else "--"
            val_acc_str = f"{val_acc:.4f}" if val_acc is not None else "--"
            
            self.loss_label.config(text=f"训练损失: {train_loss:.4f} | 验证损失: {val_loss_str}")
            self.acc_label.config(text=f"训练准确率: {train_acc:.4f} | 验证准确率: {val_acc_str}")
            
            log_msg = f"Epoch {epoch}/{total_epochs}: loss={train_loss:.4f}, acc={train_acc:.4f}"
            if val_loss is not None:
                log_msg += f", val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
            self._append_log(log_msg)
            
            self._update_realtime_plots()
            self._check_overfitting()
            
        except Exception as e:
            self.logger.warning(f"Metrics update error: {e}")
    
    def _update_realtime_plots(self):
        try:
            if len(self.train_loss_history) == 0:
                return
            
            epochs = range(1, len(self.train_loss_history) + 1)
            
            self.ax_loss.clear()
            self.ax_loss.plot(epochs, self.train_loss_history, 'b-o', label='训练损失', linewidth=1.5, markersize=3)
            
            if len(self.val_loss_history) == len(self.train_loss_history):
                self.ax_loss.plot(epochs, self.val_loss_history, 'r-s', label='验证损失', linewidth=1.5, markersize=3)
            
            self.ax_loss.set_title('损失曲线 (实时)', fontsize=11, fontweight='bold')
            self.ax_loss.set_xlabel('迭代次数', fontsize=9)
            self.ax_loss.set_ylabel('损失值', fontsize=9)
            self.ax_loss.legend(fontsize=9)
            self.ax_loss.grid(True, alpha=0.3, linestyle='--')
            
            self.ax_acc.clear()
            self.ax_acc.plot(epochs, self.train_acc_history, 'b-o', label='训练准确率', linewidth=1.5, markersize=3)
            
            if len(self.val_acc_history) == len(self.train_acc_history):
                self.ax_acc.plot(epochs, self.val_acc_history, 'r-s', label='验证准确率', linewidth=1.5, markersize=3)
            
            self.ax_acc.set_title('准确率曲线 (实时)', fontsize=11, fontweight='bold')
            self.ax_acc.set_xlabel('迭代次数', fontsize=9)
            self.ax_acc.set_ylabel('准确率', fontsize=9)
            self.ax_acc.legend(fontsize=9)
            self.ax_acc.grid(True, alpha=0.3, linestyle='--')
            
            self.realtime_canvas.draw()
            
        except Exception as e:
            self.logger.warning(f"Realtime plot update error: {e}")
    
    def _check_overfitting(self):
        try:
            min_epochs = 5
            if len(self.val_loss_history) >= min_epochs and len(self.train_loss_history) >= min_epochs:
                recent_val = self.val_loss_history[-min_epochs:]
                recent_train = self.train_loss_history[-min_epochs:]
                
                val_early_avg = sum(recent_val[:3]) / 3
                val_late_avg = sum(recent_val[-3:]) / 3
                train_early_avg = sum(recent_train[:3]) / 3
                train_late_avg = sum(recent_train[-3:]) / 3
                
                val_trend_up = val_late_avg > val_early_avg * 1.01
                train_trend_down = train_late_avg < train_early_avg
                
                num_val_rising = sum(1 for i in range(len(recent_val) - 1) if recent_val[i + 1] > recent_val[i] * 1.005)
                num_train_falling = sum(1 for i in range(len(recent_train) - 1) if recent_train[i + 1] < recent_train[i])
                
                val_mostly_rising = num_val_rising >= len(recent_val) - 2
                train_mostly_falling = num_train_falling >= len(recent_train) - 2
                
                possible_overfit = (val_trend_up and train_trend_down) or (val_mostly_rising and train_mostly_falling)
                
                if possible_overfit:
                    self.overfit_warning_label.config(text="⚠ 警告: 可能出现过拟合!")
                    if not hasattr(self, '_last_overfit_warning') or self._last_overfit_warning != recent_val[-1]:
                        self._append_log("⚠ WARNING: Possible overfitting detected - validation loss rising while training loss falling!")
                        self._last_overfit_warning = recent_val[-1]
                else:
                    self.overfit_warning_label.config(text="")
            else:
                self.overfit_warning_label.config(text="")
                
        except Exception as e:
            self.logger.warning(f"Overfit check error: {e}")
    
    def _handle_training_result(self, result):
        try:
            status, data, model = result
            
            if status == 'success':
                self._append_log("\n" + "=" * 50)
                self._append_log("训练完成!")
                
                history = data
                if history:
                    self._append_log(f"总迭代次数: {len(history.get('train_loss', []))}")
                
                if model:
                    self.model = model
                    if self.inference_engine is None:
                        self.inference_engine = InferenceEngine(config=self.config)
                    self.inference_engine.model = self.model
                    if self.class_names:
                        self.inference_engine.set_class_names(self.class_names)
                
                self.current_status_label.config(text="当前状态: 训练完成", foreground='#006400')
                self._update_status("训练完成!")
                
                messagebox.showinfo("完成", "模型训练完成！")
                
            elif status == 'error':
                self._append_log(f"\n训练出错: {data}")
                self.current_status_label.config(text="当前状态: 训练出错", foreground='#FF0000')
                self._update_status(f"训练出错: {data}")
                messagebox.showerror("错误", f"训练过程中出错: {data}")
            
            self._training_completed()
            
        except Exception as e:
            self.logger.error(f"Training result handling error: {e}")
    
    def _training_completed(self):
        self.training_thread = None
        self.train_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)
    
    def _append_log(self, message):
        try:
            from datetime import datetime
            timestamp = datetime.now().strftime('%H:%M:%S')
            self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
            self.log_text.see(tk.END)
        except Exception as e:
            self.logger.warning(f"Log append error: {e}")
    
    def _update_status(self, message):
        try:
            self.status_var.set(message)
            self.root.update_idletasks()
        except Exception as e:
            self.logger.warning(f"Status update error: {e}")
    
    def _update_config_display(self):
        try:
            self.config_text.config(state=tk.NORMAL)
            self.config_text.delete(1.0, tk.END)
            
            config_info = f"""图像配置:
  目标尺寸: {self.config.IMAGE_SIZE}
  通道数: {self.config.NUM_CHANNELS}
  支持格式: {', '.join(self.config.VALID_IMAGE_EXTENSIONS)}

数据集划分:
  训练集比例: {self.config.TRAIN_RATIO}
  验证集比例: {self.config.VAL_RATIO}
  测试集比例: {self.config.TEST_RATIO}

网络结构:
  隐藏层: {self.config.HIDDEN_LAYERS}
  激活函数: {self.config.ACTIVATION}
  输出激活函数: {self.config.OUTPUT_ACTIVATION}

训练参数:
  学习率: {self.config.LEARNING_RATE}
  迭代次数: {self.config.EPOCHS}
  批次大小: {self.config.BATCH_SIZE}
  正则化系数: {self.config.REGULARIZATION}
  Dropout率: {self.config.DROPOUT_RATE}

数据增强:
  启用: {self.config.AUGMENTATION_ENABLED}
  参数: {self.config.AUGMENTATION_PARAMS}

随机种子: {self.config.RANDOM_SEED}
日志级别: {self.config.LOG_LEVEL}
"""
            self.config_text.insert(tk.END, config_info)
            self.config_text.config(state=tk.DISABLED)
        except Exception as e:
            self.logger.error(f"Config display update error: {e}")
    
    def _update_network_info(self):
        try:
            self.network_info_text.config(state=tk.NORMAL)
            self.network_info_text.delete(1.0, tk.END)
            
            if self.model:
                info = f"""当前加载的模型:

输入层: {self.model.input_size} 神经元
隐藏层:
"""
                for i, size in enumerate(self.model.hidden_layers):
                    info += f"  隐藏层 {i+1}: {size} 神经元\n"
                
                info += f"""输出层: {self.model.output_size} 神经元

权重矩阵形状:
"""
                for i, w in enumerate(self.model.weights):
                    info += f"  层 {i}: {w.shape}\n"
                
                history = self._get_safe_training_history()
                train_loss = history.get('train_loss', [])
                if train_loss:
                    info += f"\n训练历史:"
                    info += f"\n  总迭代次数: {len(train_loss)}"
                    info += f"\n  最终训练损失: {train_loss[-1]:.6f}"
                    train_acc = history.get('train_accuracy', [])
                    if train_acc:
                        info += f"\n  最终训练准确率: {train_acc[-1]:.4f}"
            else:
                info = f"""当前配置的网络结构 (未加载模型):

输入层: 根据图像尺寸自动计算
隐藏层: {self.config.HIDDEN_LAYERS}
输出层: 根据类别数量自动计算

请加载数据集并训练模型，或加载已保存的模型。
"""
            
            self.network_info_text.insert(tk.END, info)
            self.network_info_text.config(state=tk.DISABLED)
            
        except Exception as e:
            self.logger.error(f"Network info update error: {e}")
    
    def _select_image(self):
        try:
            file_path = filedialog.askopenfilename(
                title="选择图像文件",
                filetypes=[
                    ("图像文件", "*.png *.jpg *.jpeg *.bmp *.ppm *.tiff *.tif"),
                    ("所有文件", "*.*")
                ]
            )
            
            if file_path:
                self.current_image_path = file_path
                self._load_and_display_image(file_path)
        except Exception as e:
            self.logger.error(f"Image selection error: {e}")
            messagebox.showerror("错误", f"选择图像时出错: {str(e)}")
    
    def _load_and_display_image(self, image_path):
        try:
            img = Image.open(image_path)
            img.thumbnail((300, 300))
            self.current_image = img
            
            photo = ImageTk.PhotoImage(img)
            self.image_label.config(image=photo, text="")
            self.image_label.image = photo
            
            self._update_status(f"已加载图像: {os.path.basename(image_path)}")
        except Exception as e:
            self.logger.error(f"Image load error: {e}")
            messagebox.showerror("错误", f"无法加载图像: {str(e)}")
    
    def _recognize_image(self):
        if self.model is None:
            messagebox.showwarning("警告", "请先加载或训练模型")
            return
        
        if self.current_image is None:
            messagebox.showwarning("警告", "请先选择图像")
            return
        
        try:
            self._update_status("正在识别...")
            
            if self.inference_engine is None:
                self.inference_engine = InferenceEngine(config=self.config)
                self.inference_engine.model = self.model
                if self.class_names:
                    self.inference_engine.set_class_names(self.class_names)
            
            result = self.inference_engine.predict_single(self.current_image_path, return_probs=True)
            
            if result:
                self._display_recognition_result(result)
                self._update_status("识别完成")
            else:
                messagebox.showerror("错误", "识别失败")
                
        except Exception as e:
            self.logger.error(f"Recognition error: {e}")
            messagebox.showerror("错误", f"识别过程中出错: {str(e)}")
    
    def _display_recognition_result(self, result):
        try:
            self.result_text.config(state=tk.NORMAL)
            self.result_text.delete(1.0, tk.END)
            
            class_name = result.get('class_name', f"类别 {result['predicted_class']}")
            
            result_str = f"""识别结果:
------------------------
预测类别: {result['predicted_class']}
类别名称: {class_name}
置信度: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)
"""
            
            if 'probabilities' in result:
                result_str += "\nTop 5 预测:\n"
                probs = np.array(result['probabilities'])
                top5_indices = np.argsort(probs)[-5:][::-1]
                
                for i, idx in enumerate(top5_indices):
                    class_name = self.class_names[idx] if self.class_names else f"类别 {idx}"
                    result_str += f"  {i+1}. {class_name}: {probs[idx]:.4f} ({probs[idx]*100:.2f}%)\n"
            
            self.result_text.insert(tk.END, result_str)
            self.result_text.config(state=tk.DISABLED)
        except Exception as e:
            self.logger.error(f"Result display error: {e}")
    
    def _load_dataset(self):
        folder_path = filedialog.askdirectory(title="选择数据集文件夹")
        
        if folder_path:
            try:
                self._update_status("正在加载数据集...")
                
                self.dataset, self.class_names, input_shape = self.data_loader.load_and_prepare_dataset(
                    folder_path, one_hot=True
                )
                
                if self.dataset is None:
                    messagebox.showerror("错误", "无法加载数据集，请检查文件夹结构")
                    return
                
                if self.config.AUGMENTATION_ENABLED:
                    self._update_status("正在应用数据增强...")
                    self.dataset = self.data_augmentation.augment_dataset(self.dataset, augmentation_factor=2)
                
                self._update_data_info()
                self._update_status(f"数据集加载完成，共 {len(self.class_names)} 个类别")
                messagebox.showinfo("成功", f"数据集加载完成！\n类别数: {len(self.class_names)}")
                
            except Exception as e:
                self.logger.error(f"Dataset load error: {e}")
                messagebox.showerror("错误", f"加载数据集时出错: {str(e)}")
    
    def _update_data_info(self):
        try:
            self.data_info_text.config(state=tk.NORMAL)
            self.data_info_text.delete(1.0, tk.END)
            
            info_str = "数据集信息:\n"
            info_str += "=" * 40 + "\n\n"
            
            info_str += f"类别数量: {len(self.class_names)}\n\n"
            
            if self.dataset:
                for key in self.dataset:
                    if self.dataset[key] is not None:
                        X, y = self.dataset[key]
                        info_str += f"{key.upper()}集:\n"
                        info_str += f"  样本数: {len(X)}\n"
                        info_str += f"  图像形状: {X.shape[1:]}\n"
                        info_str += f"  标签形状: {y.shape[1:]}\n\n"
            
            info_str += "\n类别列表:\n"
            info_str += "-" * 40 + "\n"
            for i, name in enumerate(self.class_names[:20]):
                info_str += f"  {i}: {name}\n"
            if len(self.class_names) > 20:
                info_str += f"  ... 还有 {len(self.class_names) - 20} 个类别\n"
            
            self.data_info_text.insert(tk.END, info_str)
            self.data_info_text.config(state=tk.DISABLED)
        except Exception as e:
            self.logger.error(f"Data info update error: {e}")
    
    def _view_samples(self):
        if self.dataset is None or self.dataset.get('train') is None:
            messagebox.showwarning("警告", "请先加载数据集")
            return
        
        try:
            X_train, y_train = self.dataset['train']
            
            num_samples = min(9, len(X_train))
            indices = np.random.choice(len(X_train), num_samples, replace=False)
            
            fig, axes = plt.subplots(3, 3, figsize=(10, 10))
            axes = axes.flatten()
            
            for i, idx in enumerate(indices):
                img = X_train[idx]
                if img.max() <= 1.0:
                    img = (img * 255).astype(np.uint8)
                
                if len(img.shape) == 3 and img.shape[2] == 3:
                    axes[i].imshow(img)
                else:
                    if len(img.shape) == 3:
                        img = img[:, :, 0]
                    axes[i].imshow(img, cmap='gray')
                
                class_idx = np.argmax(y_train[idx])
                class_name = self.class_names[class_idx] if self.class_names else str(class_idx)
                axes[i].set_title(f"Class: {class_name}")
                axes[i].axis('off')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Sample view error: {e}")
            messagebox.showerror("错误", f"显示样本时出错: {str(e)}")
    
    def _open_train_config(self):
        config_window = tk.Toplevel(self.root)
        config_window.title("训练参数配置")
        config_window.geometry("400x350")
        config_window.resizable(False, False)
        
        ttk.Label(config_window, text="学习率:").grid(row=0, column=0, sticky=tk.W, padx=20, pady=10)
        lr_entry = ttk.Entry(config_window, width=20)
        lr_entry.insert(0, str(self.config.LEARNING_RATE))
        lr_entry.grid(row=0, column=1, padx=20, pady=10)
        
        ttk.Label(config_window, text="迭代次数:").grid(row=1, column=0, sticky=tk.W, padx=20, pady=10)
        epochs_entry = ttk.Entry(config_window, width=20)
        epochs_entry.insert(0, str(self.config.EPOCHS))
        epochs_entry.grid(row=1, column=1, padx=20, pady=10)
        
        ttk.Label(config_window, text="批次大小:").grid(row=2, column=0, sticky=tk.W, padx=20, pady=10)
        batch_entry = ttk.Entry(config_window, width=20)
        batch_entry.insert(0, str(self.config.BATCH_SIZE))
        batch_entry.grid(row=2, column=1, padx=20, pady=10)
        
        ttk.Label(config_window, text="正则化系数:").grid(row=3, column=0, sticky=tk.W, padx=20, pady=10)
        reg_entry = ttk.Entry(config_window, width=20)
        reg_entry.insert(0, str(self.config.REGULARIZATION))
        reg_entry.grid(row=3, column=1, padx=20, pady=10)
        
        ttk.Label(config_window, text="Dropout率:").grid(row=4, column=0, sticky=tk.W, padx=20, pady=10)
        dropout_entry = ttk.Entry(config_window, width=20)
        dropout_entry.insert(0, str(self.config.DROPOUT_RATE))
        dropout_entry.grid(row=4, column=1, padx=20, pady=10)
        
        def save_config():
            try:
                self.config.LEARNING_RATE = float(lr_entry.get())
                self.config.EPOCHS = int(epochs_entry.get())
                self.config.BATCH_SIZE = int(batch_entry.get())
                self.config.REGULARIZATION = float(reg_entry.get())
                self.config.DROPOUT_RATE = float(dropout_entry.get())
                
                self._update_config_display()
                messagebox.showinfo("成功", "参数配置已保存")
                config_window.destroy()
            except ValueError as e:
                messagebox.showerror("错误", f"参数格式错误: {str(e)}")
        
        button_frame = ttk.Frame(config_window)
        button_frame.grid(row=5, column=0, columnspan=2, pady=20)
        
        ttk.Button(button_frame, text="保存", command=save_config).pack(side=tk.LEFT, padx=20)
        ttk.Button(button_frame, text="取消", command=config_window.destroy).pack(side=tk.LEFT, padx=20)
    
    def _start_training(self):
        if self.dataset is None or self.dataset.get('train') is None:
            messagebox.showwarning("警告", "请先加载数据集")
            return
        
        if self.training_thread and self.training_thread.is_alive():
            messagebox.showwarning("警告", "训练正在进行中，请等待完成或停止训练")
            return
        
        try:
            X_train, y_train = self.dataset['train']
            X_val, y_val = self.dataset.get('val', (None, None))
            
            input_size = np.prod(X_train.shape[1:])
            output_size = y_train.shape[1]
            
            try:
                learning_rate = float(self.lr_entry.get())
                epochs = int(self.epochs_entry.get())
                batch_size = int(self.batch_entry.get())
            except ValueError:
                learning_rate = self.config.LEARNING_RATE
                epochs = self.config.EPOCHS
                batch_size = self.config.BATCH_SIZE
            
            self._update_status("正在初始化神经网络...")
            self._append_log(f"初始化神经网络: input={input_size}, hidden={self.config.HIDDEN_LAYERS}, output={output_size}")
            
            self.model = NeuralNetwork(
                input_size=input_size,
                hidden_layers=self.config.HIDDEN_LAYERS,
                output_size=output_size,
                config=self.config
            )
            
            self.trainer = Trainer(self.model, self.config)
            
            self.train_loss_history = []
            self.train_acc_history = []
            self.val_loss_history = []
            self.val_acc_history = []
            
            self._init_realtime_plots()
            
            self.progress_queue = queue.Queue()
            self.metrics_queue = queue.Queue()
            self.result_queue = queue.Queue()
            
            self.training_thread = TrainingThread(
                self.trainer,
                X_train, y_train,
                X_val, y_val,
                learning_rate, epochs, batch_size,
                self.progress_queue,
                self.metrics_queue,
                self.result_queue
            )
            
            self.training_thread.start()
            
            self.train_button.config(state=tk.DISABLED)
            self.stop_button.config(state=tk.NORMAL)
            self.current_status_label.config(text="当前状态: 训练中...", foreground='#0000FF')
            
            self._update_status("训练已开始...")
            self._append_log("训练线程启动")
            
        except Exception as e:
            self.logger.error(f"Training start error: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
            messagebox.showerror("错误", f"启动训练时出错: {str(e)}")
    
    def _stop_training(self):
        if self.trainer:
            self.trainer.request_stop()
        
        if self.training_thread and self.training_thread.is_alive():
            self._update_status("正在停止训练...")
            self._append_log("停止训练请求已发送")
            self.current_status_label.config(text="当前状态: 正在停止...", foreground='#FF8C00')
            messagebox.showinfo("信息", "停止训练请求已发送，训练将在下一个检查点停止")
        else:
            self._training_completed()
            messagebox.showinfo("信息", "当前没有正在进行的训练")
    
    def _load_model(self):
        file_path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[
                ("模型文件", "*.pkl"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                self._update_status("正在加载模型...")
                self.model = NeuralNetwork.load_model(file_path)
                
                if self.model is None:
                    messagebox.showerror("错误", "模型加载失败")
                    return
                
                if self.inference_engine is None:
                    self.inference_engine = InferenceEngine(config=self.config)
                self.inference_engine.model = self.model
                
                self._update_network_info()
                
                self._update_status(f"模型已加载: {os.path.basename(file_path)}")
                messagebox.showinfo("成功", "模型加载完成！")
                
            except Exception as e:
                self.logger.error(f"Model load error: {e}")
                messagebox.showerror("错误", f"加载模型时出错: {str(e)}")
    
    def _save_model(self):
        if self.model is None:
            messagebox.showwarning("警告", "没有可保存的模型")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="保存模型",
            defaultextension=".pkl",
            filetypes=[
                ("Pickle文件", "*.pkl"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                success = self.model.save_model(file_path)
                if success:
                    self._update_status(f"模型已保存: {os.path.basename(file_path)}")
                    messagebox.showinfo("成功", "模型保存完成！")
                else:
                    messagebox.showerror("错误", "模型保存失败")
            except Exception as e:
                self.logger.error(f"Model save error: {e}")
                messagebox.showerror("错误", f"保存模型时出错: {str(e)}")
    
    def _show_network_structure(self):
        try:
            if self.model:
                self.visualizer.draw_network_topology(
                    self.model.input_size,
                    self.model.hidden_layers,
                    self.model.output_size,
                    show=True,
                    title="神经网络拓扑结构"
                )
            else:
                messagebox.showinfo("信息", "请先加载或训练模型以查看网络结构")
        except Exception as e:
            self.logger.error(f"Network structure display error: {e}")
            messagebox.showerror("错误", f"显示网络结构时出错: {str(e)}")
    
    def _export_network_topology(self):
        try:
            if self.model is None:
                messagebox.showwarning("警告", "请先加载或训练模型")
                return
            
            file_path = filedialog.asksaveasfilename(
                title="导出网络拓扑图",
                defaultextension=".png",
                filetypes=[
                    ("PNG图片", "*.png"),
                    ("所有文件", "*.*")
                ]
            )
            
            if file_path:
                self.visualizer.draw_network_topology(
                    self.model.input_size,
                    self.model.hidden_layers,
                    self.model.output_size,
                    save_path=file_path,
                    show=False
                )
                self._update_status(f"拓扑图已导出: {os.path.basename(file_path)}")
                messagebox.showinfo("成功", "网络拓扑图导出完成！")
                
        except Exception as e:
            self.logger.error(f"Topology export error: {e}")
            messagebox.showerror("错误", f"导出拓扑图时出错: {str(e)}")
    
    def _export_training_history(self):
        try:
            history = self._get_safe_training_history()
            if not history.get('train_loss'):
                messagebox.showwarning("警告", "没有训练历史数据")
                return
            
            file_path = filedialog.asksaveasfilename(
                title="导出训练历史图",
                defaultextension=".png",
                filetypes=[
                    ("PNG图片", "*.png"),
                    ("所有文件", "*.*")
                ]
            )
            
            if file_path:
                self.visualizer.draw_training_history(
                    history,
                    save_path=file_path,
                    show=False
                )
                self._update_status(f"训练历史图已导出: {os.path.basename(file_path)}")
                messagebox.showinfo("成功", "训练历史图导出完成！")
                
        except Exception as e:
            self.logger.error(f"Training history export error: {e}")
            messagebox.showerror("错误", f"导出训练历史图时出错: {str(e)}")
    
    def _refresh_visualization(self):
        try:
            history = self._get_safe_training_history()
            train_loss = history.get('train_loss', [])
            
            if train_loss:
                self.train_loss_history = train_loss.copy()
                self.train_acc_history = history.get('train_accuracy', []).copy()
                self.val_loss_history = history.get('val_loss', []).copy()
                self.val_acc_history = history.get('val_accuracy', []).copy()
                self._update_realtime_plots()
                self._update_status("可视化已刷新")
            else:
                self._init_realtime_plots()
                messagebox.showinfo("信息", "没有训练历史数据")
        except Exception as e:
            self.logger.error(f"Visualization refresh error: {e}")
    
    def _single_image_inference(self):
        self._select_image()
    
    def _batch_image_inference(self):
        pass
    
    def _select_batch_folder(self):
        folder_path = filedialog.askdirectory(title="选择图像文件夹")
        
        if folder_path:
            self.batch_folder = folder_path
            self.batch_folder_label.config(text=f"已选择: {os.path.basename(folder_path)}")
            self._update_status(f"已选择文件夹: {folder_path}")
    
    def _start_batch_inference(self):
        if self.model is None:
            messagebox.showwarning("警告", "请先加载或训练模型")
            return
        
        if not hasattr(self, 'batch_folder') or not self.batch_folder:
            messagebox.showwarning("警告", "请先选择图像文件夹")
            return
        
        if self.batch_inference_thread and self.batch_inference_thread.is_alive():
            messagebox.showwarning("警告", "批量识别正在进行中")
            return
        
        try:
            image_paths = []
            for filename in os.listdir(self.batch_folder):
                if self.config.is_valid_image_file(filename):
                    full_path = os.path.join(self.batch_folder, filename)
                    if os.path.isfile(full_path):
                        image_paths.append(full_path)
            
            if not image_paths:
                messagebox.showwarning("警告", "文件夹中没有找到有效的图像文件")
                return
            
            if self.inference_engine is None:
                self.inference_engine = InferenceEngine(config=self.config)
                self.inference_engine.model = self.model
                if self.class_names:
                    self.inference_engine.set_class_names(self.class_names)
            
            self.batch_progress_queue = queue.Queue()
            self.batch_result_queue = queue.Queue()
            
            self.batch_inference_thread = BatchInferenceThread(
                self.inference_engine,
                image_paths,
                self.batch_progress_queue,
                self.batch_result_queue
            )
            
            self.batch_inference_thread.start()
            
            self.batch_select_button.config(state=tk.DISABLED)
            self.batch_start_button.config(state=tk.DISABLED)
            self.batch_stop_button.config(state=tk.NORMAL)
            
            self._update_status(f"批量识别已开始，共 {len(image_paths)} 张图像...")
            self._start_batch_polling()
            
        except Exception as e:
            self.logger.error(f"Batch inference start error: {e}")
            messagebox.showerror("错误", f"启动批量识别时出错: {str(e)}")
    
    def _start_batch_polling(self):
        if hasattr(self, 'batch_progress_queue'):
            try:
                while not self.batch_progress_queue.empty():
                    msg = self.batch_progress_queue.get_nowait()
                    if msg[0] == 'progress':
                        current, total, message = msg[1], msg[2], msg[3]
                        if total > 0:
                            progress = (current / total) * 100
                            self.batch_progress_var.set(progress)
                            self.batch_progress_label.config(text=f"批量识别进度: {progress:.1f}% ({current}/{total})")
                            self._update_status(message)
            except Exception as e:
                self.logger.warning(f"Batch progress polling error: {e}")
        
        if hasattr(self, 'batch_result_queue'):
            try:
                while not self.batch_result_queue.empty():
                    result = self.batch_result_queue.get_nowait()
                    self._handle_batch_result(result)
            except Exception as e:
                self.logger.warning(f"Batch result polling error: {e}")
        
        if self.batch_inference_thread and self.batch_inference_thread.is_alive():
            self.root.after(100, self._start_batch_polling)
    
    def _handle_batch_result(self, result):
        try:
            status, data = result
            
            if status == 'success':
                self.batch_results = data
                self._display_batch_results(data)
                self._update_status(f"批量识别完成，共 {len(data)} 张图像")
                messagebox.showinfo("完成", f"批量识别完成！\n共处理 {len(data)} 张图像")
            elif status == 'error':
                self._update_status(f"批量识别出错: {data}")
                messagebox.showerror("错误", f"批量识别时出错: {data}")
            
            self._batch_inference_completed()
            
        except Exception as e:
            self.logger.error(f"Batch result handling error: {e}")
    
    def _batch_inference_completed(self):
        self.batch_inference_thread = None
        self.batch_select_button.config(state=tk.NORMAL)
        self.batch_start_button.config(state=tk.NORMAL)
        self.batch_stop_button.config(state=tk.DISABLED)
    
    def _stop_batch_inference(self):
        if self.batch_inference_thread and self.batch_inference_thread.is_alive():
            self.batch_inference_thread.stop()
            self._update_status("正在停止批量识别...")
            messagebox.showinfo("信息", "停止批量识别请求已发送")
        else:
            self._batch_inference_completed()
            messagebox.showinfo("信息", "当前没有正在进行的批量识别")
    
    def _display_batch_results(self, results):
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        
        for i, result in enumerate(results):
            class_name = result.get('class_name', str(result['predicted_class']))
            confidence = f"{result['confidence']:.4f}"
            
            self.result_tree.insert("", tk.END, values=(
                i + 1,
                result.get('filename', f"图像_{i}"),
                class_name,
                confidence
            ))
    
    def _export_results(self):
        if not hasattr(self, 'batch_results') or not self.batch_results:
            messagebox.showwarning("警告", "没有可导出的结果")
            return
        
        file_path = filedialog.asksaveasfilename(
            title="导出结果",
            defaultextension=".csv",
            filetypes=[
                ("CSV文件", "*.csv"),
                ("文本文件", "*.txt"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                self.config.ensure_output_dir(file_path)
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("序号,文件名,预测类别,类别名称,置信度\n")
                    for i, result in enumerate(self.batch_results):
                        class_name = result.get('class_name', str(result['predicted_class']))
                        f.write(f"{i+1},{result.get('filename','')},{result['predicted_class']},{class_name},{result['confidence']:.4f}\n")
                
                self._update_status(f"结果已导出: {os.path.basename(file_path)}")
                messagebox.showinfo("成功", "结果导出完成！")
                
            except Exception as e:
                self.logger.error(f"Result export error: {e}")
                messagebox.showerror("错误", f"导出结果时出错: {str(e)}")
    
    def _plot_loss(self):
        history = self._get_safe_training_history()
        train_loss = history.get('train_loss', [])
        
        if not train_loss:
            messagebox.showwarning("警告", "没有训练历史数据")
            return
        
        try:
            self.ax.clear()
            
            val_loss = history.get('val_loss', [])
            
            epochs = range(1, len(train_loss) + 1)
            
            self.ax.plot(epochs, train_loss, 'b-', label='训练损失', linewidth=2)
            if val_loss and len(val_loss) == len(train_loss):
                self.ax.plot(epochs, val_loss, 'r-', label='验证损失', linewidth=2)
            
            self.ax.set_title('训练和验证损失', fontsize=14, fontweight='bold')
            self.ax.set_xlabel('迭代次数', fontsize=12)
            self.ax.set_ylabel('损失', fontsize=12)
            self.ax.legend(fontsize=11)
            self.ax.grid(True, alpha=0.3)
            
            self.canvas.draw()
        except Exception as e:
            self.logger.error(f"Loss plot error: {e}")
            messagebox.showerror("错误", f"绘制损失曲线时出错: {str(e)}")
    
    def _plot_accuracy(self):
        history = self._get_safe_training_history()
        train_acc = history.get('train_accuracy', [])
        
        if not train_acc:
            messagebox.showwarning("警告", "没有训练历史数据")
            return
        
        try:
            self.ax.clear()
            
            val_acc = history.get('val_accuracy', [])
            
            epochs = range(1, len(train_acc) + 1)
            
            self.ax.plot(epochs, train_acc, 'b-', label='训练准确率', linewidth=2)
            if val_acc and len(val_acc) == len(train_acc):
                self.ax.plot(epochs, val_acc, 'r-', label='验证准确率', linewidth=2)
            
            self.ax.set_title('训练和验证准确率', fontsize=14, fontweight='bold')
            self.ax.set_xlabel('迭代次数', fontsize=12)
            self.ax.set_ylabel('准确率', fontsize=12)
            self.ax.legend(fontsize=11)
            self.ax.grid(True, alpha=0.3)
            
            self.canvas.draw()
        except Exception as e:
            self.logger.error(f"Accuracy plot error: {e}")
            messagebox.showerror("错误", f"绘制准确率曲线时出错: {str(e)}")
    
    def _preview_augmentation(self):
        if self.dataset is None or self.dataset.get('train') is None:
            messagebox.showwarning("警告", "请先加载数据集")
            return
        
        try:
            X_train, _ = self.dataset['train']
            
            idx = np.random.randint(0, len(X_train))
            original_img = X_train[idx]
            
            if original_img.max() <= 1.0:
                original_img = (original_img * 255).astype(np.uint8)
            
            pil_img = Image.fromarray(original_img)
            
            num_augments = 5
            augmented_imgs = [pil_img]
            
            for _ in range(num_augments - 1):
                augmented = self.data_augmentation.apply_augmentation(pil_img.copy())
                augmented_imgs.append(augmented)
            
            fig, axes = plt.subplots(1, num_augments, figsize=(15, 3))
            
            titles = ['Original', 'Rotation', 'Shift', 'Zoom', 'Brightness']
            
            for i, (img, title) in enumerate(zip(augmented_imgs, titles)):
                axes[i].imshow(img)
                axes[i].set_title(title, fontsize=10, fontweight='bold')
                axes[i].axis('off')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            self.logger.error(f"Augmentation preview error: {e}")
            messagebox.showerror("错误", f"预览数据增强时出错: {str(e)}")
    
    def _show_about(self):
        about_text = """交通标志识别系统 v2.0

基于人工神经网络的交通标志识别系统

新增功能:
- ✅ 多线程训练，界面不卡死
- ✅ 实时可视化看板
- ✅ 真正的停止训练机制
- ✅ 网络拓扑图生成
- ✅ 多线程批量识别
- ✅ 过拟合检测警告

功能特性:
- 数据读取与预处理
- 数据增强
- BP神经网络（从零实现）
- 模型训练
- 单张/批量图像识别
- 可视化界面

技术栈:
- Python 3
- NumPy
- PIL/Pillow
- Matplotlib
- Tkinter

MIT License
"""
        messagebox.showinfo("关于", about_text)
    
    def _on_close(self):
        try:
            if self.training_thread and self.training_thread.is_alive():
                if messagebox.askyesno("确认", "训练正在进行中，确定要退出吗？"):
                    self.trainer.request_stop()
                    self.root.destroy()
            else:
                self.root.destroy()
        except Exception as e:
            self.logger.error(f"Close error: {e}")
            self.root.destroy()


def main():
    try:
        root = tk.Tk()
        app = TrafficSignRecognitionApp(root)
        root.protocol("WM_DELETE_WINDOW", app._on_close)
        root.mainloop()
    except Exception as e:
        print(f"Application error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
