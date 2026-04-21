import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from config import Config
from data_loader import DataLoader
from data_augmentation import DataAugmentation
from neural_network import NeuralNetwork
from trainer import Trainer
from inference import InferenceEngine

class TrafficSignRecognitionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("交通标志识别系统")
        self.root.geometry("1200x800")
        self.root.resizable(True, True)
        
        self.config = Config()
        self.config.create_dirs()
        
        self.data_loader = DataLoader(self.config)
        self.data_augmentation = DataAugmentation(self.config)
        self.model = None
        self.trainer = None
        self.inference_engine = None
        self.class_names = None
        self.dataset = None
        
        self.current_image = None
        self.current_image_path = None
        
        self._create_menu()
        self._create_main_layout()
        self._create_status_bar()
        
        self._update_status("系统就绪，准备开始...")
    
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
        file_menu.add_command(label="退出", command=self.root.quit)
        
        train_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="训练", menu=train_menu)
        train_menu.add_command(label="配置训练参数", command=self._open_train_config)
        train_menu.add_command(label="开始训练", command=self._start_training)
        
        inference_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="识别", menu=inference_menu)
        inference_menu.add_command(label="单张图像识别", command=self._single_image_inference)
        inference_menu.add_command(label="批量图像识别", command=self._batch_image_inference)
        
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="帮助", menu=help_menu)
        help_menu.add_command(label="关于", command=self._show_about)
    
    def _create_main_layout(self):
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        left_frame = ttk.Frame(main_paned, width=400)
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
        
        self.result_text = tk.Text(result_frame, height=8, wrap=tk.WORD, state=tk.DISABLED)
        self.result_text.pack(fill=tk.BOTH, expand=True)
    
    def _create_data_info(self, parent):
        info_frame = ttk.LabelFrame(parent, text="数据集统计", padding=10)
        info_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.data_info_text = tk.Text(info_frame, height=15, wrap=tk.WORD, state=tk.DISABLED)
        self.data_info_text.pack(fill=tk.BOTH, expand=True)
        
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(button_frame, text="加载数据集", command=self._load_dataset).pack(side=tk.LEFT, padx=5)
        ttk.Button(button_frame, text="查看样本", command=self._view_samples).pack(side=tk.LEFT, padx=5)
    
    def _create_config_display(self, parent):
        config_frame = ttk.LabelFrame(parent, text="当前配置", padding=10)
        config_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.config_text = tk.Text(config_frame, height=20, wrap=tk.WORD, state=tk.DISABLED)
        self.config_text.pack(fill=tk.BOTH, expand=True)
        
        self._update_config_display()
    
    def _create_right_panel(self, parent):
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True)
        
        train_tab = ttk.Frame(notebook)
        notebook.add(train_tab, text="训练过程")
        
        self._create_training_panel(train_tab)
        
        visualize_tab = ttk.Frame(notebook)
        notebook.add(visualize_tab, text="可视化")
        
        self._create_visualization_panel(visualize_tab)
        
        batch_tab = ttk.Frame(notebook)
        notebook.add(batch_tab, text="批量识别")
        
        self._create_batch_panel(batch_tab)
    
    def _create_training_panel(self, parent):
        control_frame = ttk.LabelFrame(parent, text="训练控制", padding=10)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Label(control_frame, text="学习率:").grid(row=0, column=0, sticky=tk.W, padx=5, pady=2)
        self.lr_entry = ttk.Entry(control_frame, width=10)
        self.lr_entry.insert(0, str(self.config.LEARNING_RATE))
        self.lr_entry.grid(row=0, column=1, sticky=tk.W, padx=5, pady=2)
        
        ttk.Label(control_frame, text="迭代次数:").grid(row=0, column=2, sticky=tk.W, padx=5, pady=2)
        self.epochs_entry = ttk.Entry(control_frame, width=10)
        self.epochs_entry.insert(0, str(self.config.EPOCHS))
        self.epochs_entry.grid(row=0, column=3, sticky=tk.W, padx=5, pady=2)
        
        ttk.Label(control_frame, text="批次大小:").grid(row=1, column=0, sticky=tk.W, padx=5, pady=2)
        self.batch_entry = ttk.Entry(control_frame, width=10)
        self.batch_entry.insert(0, str(self.config.BATCH_SIZE))
        self.batch_entry.grid(row=1, column=1, sticky=tk.W, padx=5, pady=2)
        
        ttk.Button(control_frame, text="开始训练", command=self._start_training).grid(row=1, column=2, padx=5, pady=2)
        ttk.Button(control_frame, text="停止训练", command=self._stop_training).grid(row=1, column=3, padx=5, pady=2)
        
        progress_frame = ttk.LabelFrame(parent, text="训练进度", padding=10)
        progress_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(progress_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, padx=5, pady=5)
        
        self.progress_label = ttk.Label(progress_frame, text="训练进度: 0%")
        self.progress_label.pack()
        
        log_frame = ttk.LabelFrame(parent, text="训练日志", padding=10)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.log_text = tk.Text(log_frame, height=10, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(self.log_text, command=self.log_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=scrollbar.set)
    
    def _create_visualization_panel(self, parent):
        control_frame = ttk.Frame(parent)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(control_frame, text="绘制损失曲线", command=self._plot_loss).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="绘制准确率曲线", command=self._plot_accuracy).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="数据增强预览", command=self._preview_augmentation).pack(side=tk.LEFT, padx=5)
        
        plot_frame = ttk.LabelFrame(parent, text="图表显示", padding=10)
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.fig, self.ax = plt.subplots(figsize=(8, 4), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
    
    def _create_batch_panel(self, parent):
        control_frame = ttk.LabelFrame(parent, text="批量识别控制", padding=10)
        control_frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(control_frame, text="选择文件夹", command=self._select_batch_folder).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="开始批量识别", command=self._start_batch_inference).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="导出结果", command=self._export_results).pack(side=tk.LEFT, padx=5)
        
        self.batch_folder_label = ttk.Label(control_frame, text="未选择文件夹")
        self.batch_folder_label.pack(side=tk.LEFT, padx=20)
        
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
    
    def _update_status(self, message):
        self.status_var.set(message)
        self.root.update_idletasks()
    
    def _update_config_display(self):
        self.config_text.config(state=tk.NORMAL)
        self.config_text.delete(1.0, tk.END)
        
        config_info = f"""图像配置:
  目标尺寸: {self.config.IMAGE_SIZE}
  通道数: {self.config.NUM_CHANNELS}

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
"""
        self.config_text.insert(tk.END, config_info)
        self.config_text.config(state=tk.DISABLED)
    
    def _select_image(self):
        file_path = filedialog.askopenfilename(
            title="选择图像文件",
            filetypes=[
                ("图像文件", "*.png *.jpg *.jpeg *.bmp *.ppm"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            self.current_image_path = file_path
            self._load_and_display_image(file_path)
    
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
            messagebox.showerror("错误", f"识别过程中出错: {str(e)}")
    
    def _display_recognition_result(self, result):
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        
        result_str = f"""识别结果:
------------------------
预测类别: {result['predicted_class']}
类别名称: {result.get('class_name', '未知')}
置信度: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)
"""
        
        if 'probabilities' in result:
            result_str += "\nTop 5 预测:\n"
            probs = np.array(result['probabilities'])
            top5_indices = np.argsort(probs)[-5:][::-1]
            
            for i, idx in enumerate(top5_indices):
                class_name = self.class_names[idx] if self.class_names else str(idx)
                result_str += f"  {i+1}. {class_name}: {probs[idx]:.4f} ({probs[idx]*100:.2f}%)\n"
        
        self.result_text.insert(tk.END, result_str)
        self.result_text.config(state=tk.DISABLED)
    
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
                messagebox.showerror("错误", f"加载数据集时出错: {str(e)}")
    
    def _update_data_info(self):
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
        for i, name in enumerate(self.class_names):
            info_str += f"  {i}: {name}\n"
        
        self.data_info_text.insert(tk.END, info_str)
        self.data_info_text.config(state=tk.DISABLED)
    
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
            messagebox.showerror("错误", f"显示样本时出错: {str(e)}")
    
    def _open_train_config(self):
        config_window = tk.Toplevel(self.root)
        config_window.title("训练参数配置")
        config_window.geometry("400x300")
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
        
        try:
            X_train, y_train = self.dataset['train']
            X_val, y_val = self.dataset.get('val', (None, None))
            
            input_size = np.prod(X_train.shape[1:])
            output_size = y_train.shape[1]
            
            self._update_status("正在初始化神经网络...")
            
            self.model = NeuralNetwork(
                input_size=input_size,
                hidden_layers=self.config.HIDDEN_LAYERS,
                output_size=output_size,
                config=self.config
            )
            
            self.trainer = Trainer(self.model, self.config)
            
            self._update_status("开始训练...")
            self.log_text.delete(1.0, tk.END)
            
            try:
                learning_rate = float(self.lr_entry.get())
                epochs = int(self.epochs_entry.get())
                batch_size = int(self.batch_entry.get())
            except ValueError:
                learning_rate = self.config.LEARNING_RATE
                epochs = self.config.EPOCHS
                batch_size = self.config.BATCH_SIZE
            
            history = self.trainer.train(
                X_train, y_train,
                X_val, y_val,
                learning_rate=learning_rate,
                epochs=epochs,
                batch_size=batch_size,
                verbose=True,
                save_best=True,
                early_stopping=True
            )
            
            self._log_training_history(history)
            self._update_status("训练完成")
            messagebox.showinfo("完成", "模型训练完成！")
            
            if self.inference_engine is None:
                self.inference_engine = InferenceEngine(config=self.config)
            self.inference_engine.model = self.model
            if self.class_names:
                self.inference_engine.set_class_names(self.class_names)
                
        except Exception as e:
            messagebox.showerror("错误", f"训练过程中出错: {str(e)}")
    
    def _log_training_history(self, history):
        self.log_text.insert(tk.END, "训练历史:\n")
        self.log_text.insert(tk.END, "=" * 50 + "\n\n")
        
        for epoch, (train_loss, train_acc) in enumerate(zip(history['train_loss'], history['train_accuracy'])):
            log_str = f"Epoch {epoch + 1}: "
            log_str += f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}"
            
            if history.get('val_loss') and epoch < len(history['val_loss']):
                log_str += f", val_loss={history['val_loss'][epoch]:.4f}"
                log_str += f", val_acc={history['val_accuracy'][epoch]:.4f}"
            
            self.log_text.insert(tk.END, log_str + "\n")
        
        self.log_text.see(tk.END)
    
    def _stop_training(self):
        self._update_status("训练已停止")
        messagebox.showinfo("信息", "训练已停止")
    
    def _load_model(self):
        file_path = filedialog.askopenfilename(
            title="选择模型文件",
            filetypes=[
                ("模型文件", "*.pkl *.h5"),
                ("所有文件", "*.*")
            ]
        )
        
        if file_path:
            try:
                self._update_status("正在加载模型...")
                self.model = NeuralNetwork.load_model(file_path)
                
                if self.inference_engine is None:
                    self.inference_engine = InferenceEngine(config=self.config)
                self.inference_engine.model = self.model
                
                self._update_status(f"模型已加载: {os.path.basename(file_path)}")
                messagebox.showinfo("成功", "模型加载完成！")
                
            except Exception as e:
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
                self.model.save_model(file_path)
                self._update_status(f"模型已保存: {os.path.basename(file_path)}")
                messagebox.showinfo("成功", "模型保存完成！")
                
            except Exception as e:
                messagebox.showerror("错误", f"保存模型时出错: {str(e)}")
    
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
        
        try:
            self._update_status("正在进行批量识别...")
            
            if self.inference_engine is None:
                self.inference_engine = InferenceEngine(config=self.config)
                self.inference_engine.model = self.model
                if self.class_names:
                    self.inference_engine.set_class_names(self.class_names)
            
            results = self.inference_engine.predict_from_directory(self.batch_folder, return_probs=True)
            
            if results:
                self.batch_results = results
                self._display_batch_results(results)
                self._update_status(f"批量识别完成，共 {len(results)} 张图像")
            else:
                messagebox.showwarning("警告", "没有识别到任何图像")
                
        except Exception as e:
            messagebox.showerror("错误", f"批量识别时出错: {str(e)}")
    
    def _display_batch_results(self, results):
        for item in self.result_tree.get_children():
            self.result_tree.delete(item)
        
        for i, result in enumerate(results):
            class_name = result.get('class_name', str(result['predicted_class']))
            confidence = f"{result['confidence']:.4f}"
            
            self.result_tree.insert("", tk.END, values=(
                i + 1,
                f"图像_{result['original_index']}",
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
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("序号,预测类别,类别名称,置信度\n")
                    for i, result in enumerate(self.batch_results):
                        class_name = result.get('class_name', str(result['predicted_class']))
                        f.write(f"{i+1},{result['predicted_class']},{class_name},{result['confidence']:.4f}\n")
                
                self._update_status(f"结果已导出: {os.path.basename(file_path)}")
                messagebox.showinfo("成功", "结果导出完成！")
                
            except Exception as e:
                messagebox.showerror("错误", f"导出结果时出错: {str(e)}")
    
    def _plot_loss(self):
        if self.model is None or not self.model.training_history['train_loss']:
            messagebox.showwarning("警告", "没有训练历史数据")
            return
        
        self.ax.clear()
        
        train_loss = self.model.training_history['train_loss']
        val_loss = self.model.training_history.get('val_loss', [])
        
        epochs = range(1, len(train_loss) + 1)
        
        self.ax.plot(epochs, train_loss, 'b-', label='训练损失')
        if val_loss and len(val_loss) == len(train_loss):
            self.ax.plot(epochs, val_loss, 'r-', label='验证损失')
        
        self.ax.set_title('训练和验证损失')
        self.ax.set_xlabel('迭代次数')
        self.ax.set_ylabel('损失')
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        
        self.canvas.draw()
    
    def _plot_accuracy(self):
        if self.model is None or not self.model.training_history['train_accuracy']:
            messagebox.showwarning("警告", "没有训练历史数据")
            return
        
        self.ax.clear()
        
        train_acc = self.model.training_history['train_accuracy']
        val_acc = self.model.training_history.get('val_accuracy', [])
        
        epochs = range(1, len(train_acc) + 1)
        
        self.ax.plot(epochs, train_acc, 'b-', label='训练准确率')
        if val_acc and len(val_acc) == len(train_acc):
            self.ax.plot(epochs, val_acc, 'r-', label='验证准确率')
        
        self.ax.set_title('训练和验证准确率')
        self.ax.set_xlabel('迭代次数')
        self.ax.set_ylabel('准确率')
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        
        self.canvas.draw()
    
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
                axes[i].set_title(title)
                axes[i].axis('off')
            
            plt.tight_layout()
            plt.show()
            
        except Exception as e:
            messagebox.showerror("错误", f"预览数据增强时出错: {str(e)}")
    
    def _show_about(self):
        about_text = """交通标志识别系统 v1.0

基于人工神经网络的交通标志识别系统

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


def main():
    root = tk.Tk()
    app = TrafficSignRecognitionApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
