import argparse
import os
import sys
import traceback

from config import Config
from data_loader import DataLoader
from data_augmentation import DataAugmentation
from neural_network import NeuralNetwork
from trainer import Trainer
from inference import InferenceEngine
from logger import setup_logger, get_logger

logger = None

def parse_arguments():
    parser = argparse.ArgumentParser(
        description='交通标志识别系统 - 基于人工神经网络',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 启动图形界面
  python main.py --gui
  
  # 命令行模式 - 训练模型
  python main.py --train --data_dir ./data/raw --epochs 100 --learning_rate 0.001
  
  # 命令行模式 - 识别单张图像
  python main.py --predict --image ./test.png --model ./models/best_model.pkl
  
  # 命令行模式 - 批量识别
  python main.py --predict_batch --image_dir ./test_images --model ./models/best_model.pkl

注意: --gui, --train, --predict, --predict_batch 这四个参数是互斥的，只能选择其中一个
        '''
    )
    
    mode_group = parser.add_mutually_exclusive_group(required=False)
    mode_group.add_argument('--gui', action='store_true', help='启动图形用户界面')
    mode_group.add_argument('--train', action='store_true', help='训练模式')
    mode_group.add_argument('--predict', action='store_true', help='单张图像预测模式')
    mode_group.add_argument('--predict_batch', action='store_true', help='批量图像预测模式')
    
    parser.add_argument('--data_dir', type=str, help='数据集目录路径 (训练模式必需)')
    parser.add_argument('--model', type=str, help='模型文件路径 (预测模式必需)')
    parser.add_argument('--image', type=str, help='单张图像路径 (--predict 模式必需)')
    parser.add_argument('--image_dir', type=str, help='图像目录路径 (--predict_batch 模式必需)')
    
    parser.add_argument('--epochs', type=int, default=100, help='训练迭代次数 (默认: 100)')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='学习率 (默认: 0.001)')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小 (默认: 32)')
    parser.add_argument('--hidden_layers', type=str, default='256,128,64', 
                        help='隐藏层结构，逗号分隔 (默认: 256,128,64)')
    
    aug_group = parser.add_mutually_exclusive_group(required=False)
    aug_group.add_argument('--augmentation', action='store_true', default=True, 
                           help='启用数据增强 (默认: 启用)')
    aug_group.add_argument('--no_augmentation', action='store_false', dest='augmentation',
                           help='禁用数据增强')
    
    parser.add_argument('--output', type=str, help='输出结果文件路径 (预测模式可选)')
    parser.add_argument('--top_k', type=int, default=5, help='显示前K个预测结果 (默认: 5)')
    
    parser.add_argument('--log_level', type=str, default='INFO',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
                        help='日志级别 (默认: INFO)')
    parser.add_argument('--no_console_log', action='store_true',
                        help='禁用控制台日志输出 (仅保存到文件)')
    
    return parser.parse_args()

def validate_args(args):
    global logger
    
    errors = []
    warnings = []
    
    if args.train:
        if args.data_dir is None:
            errors.append("训练模式需要指定 --data_dir 参数")
        else:
            if not os.path.exists(args.data_dir):
                errors.append(f"数据集目录不存在: {args.data_dir}")
            elif not os.path.isdir(args.data_dir):
                errors.append(f"指定的路径不是目录: {args.data_dir}")
        
        try:
            hidden_layers = [int(x.strip()) for x in args.hidden_layers.split(',')]
            if not all(x > 0 for x in hidden_layers):
                errors.append("隐藏层神经元数量必须为正数")
        except ValueError:
            errors.append(f"隐藏层参数格式错误: {args.hidden_layers}, 应为逗号分隔的整数")
        
        if args.epochs <= 0:
            errors.append(f"迭代次数必须为正数，当前值: {args.epochs}")
        if args.learning_rate <= 0 or args.learning_rate >= 1:
            warnings.append(f"学习率建议在 (0, 1) 之间，当前值: {args.learning_rate}")
        if args.batch_size <= 0:
            errors.append(f"批次大小必须为正数，当前值: {args.batch_size}")
    
    if args.predict:
        if args.model is None:
            errors.append("单张预测模式需要指定 --model 参数")
        if args.image is None:
            errors.append("单张预测模式需要指定 --image 参数")
        
        if args.model and not os.path.exists(args.model):
            errors.append(f"模型文件不存在: {args.model}")
        if args.image and not os.path.exists(args.image):
            errors.append(f"图像文件不存在: {args.image}")
        
        if args.top_k <= 0:
            errors.append(f"top_k 必须为正数，当前值: {args.top_k}")
    
    if args.predict_batch:
        if args.model is None:
            errors.append("批量预测模式需要指定 --model 参数")
        if args.image_dir is None:
            errors.append("批量预测模式需要指定 --image_dir 参数")
        
        if args.model and not os.path.exists(args.model):
            errors.append(f"模型文件不存在: {args.model}")
        if args.image_dir and not os.path.exists(args.image_dir):
            errors.append(f"图像目录不存在: {args.image_dir}")
        elif args.image_dir and not os.path.isdir(args.image_dir):
            errors.append(f"指定的路径不是目录: {args.image_dir}")
    
    for warning in warnings:
        if logger:
            logger.warning(warning)
        else:
            print(f"Warning: {warning}")
    
    if errors:
        error_msg = "\n".join([f"  - {e}" for e in errors])
        if logger:
            logger.error(f"参数验证失败:\n{error_msg}")
        else:
            print(f"Error: 参数验证失败:\n{error_msg}")
        return False
    
    return True

def train_model(args):
    global logger
    logger.info("=" * 60)
    logger.info("交通标志识别系统 - 训练模式")
    logger.info("=" * 60)
    
    try:
        config = Config()
        config.create_dirs()
        
        try:
            config.LEARNING_RATE = float(args.learning_rate)
            config.EPOCHS = int(args.epochs)
            config.BATCH_SIZE = int(args.batch_size)
            config.HIDDEN_LAYERS = [int(x.strip()) for x in args.hidden_layers.split(',')]
            if args.augmentation is not None:
                config.AUGMENTATION_ENABLED = args.augmentation
        except Exception as e:
            logger.error(f"参数解析错误: {e}")
            return None
        
        data_dir = args.data_dir if args.data_dir else config.RAW_DATA_DIR
        
        logger.info(f"\n[1/4] 加载数据集...")
        logger.info(f"  数据集目录: {data_dir}")
        
        data_loader = DataLoader(config)
        dataset, class_names, input_shape = data_loader.load_and_prepare_dataset(
            data_dir, one_hot=True
        )
        
        if dataset is None:
            logger.error("无法加载数据集")
            return None
        
        logger.info(f"  类别数量: {len(class_names)}")
        for key in dataset:
            if dataset[key] is not None:
                X, y = dataset[key]
                logger.info(f"  {key.upper()}集: {len(X)} 样本")
        
        if config.AUGMENTATION_ENABLED:
            logger.info(f"\n[2/4] 应用数据增强...")
            try:
                data_augmentation = DataAugmentation(config)
                dataset = data_augmentation.augment_dataset(dataset, augmentation_factor=2)
                logger.info("数据增强完成")
            except Exception as e:
                logger.warning(f"数据增强失败，将使用原始数据: {e}")
        
        logger.info(f"\n[3/4] 初始化神经网络...")
        logger.info(f"  输入大小: {input_shape}")
        logger.info(f"  隐藏层: {config.HIDDEN_LAYERS}")
        logger.info(f"  输出类别数: {len(class_names)}")
        
        try:
            X_train, y_train = dataset['train']
            input_size = X_train[0].flatten().shape[0]
            output_size = y_train.shape[1]
            
            model = NeuralNetwork(
                input_size=input_size,
                hidden_layers=config.HIDDEN_LAYERS,
                output_size=output_size,
                config=config
            )
            
            trainer = Trainer(model, config)
            
        except Exception as e:
            logger.error(f"神经网络初始化失败: {e}")
            logger.debug(traceback.format_exc())
            return None
        
        X_val, y_val = dataset.get('val', (None, None))
        
        logger.info(f"\n[4/4] 开始训练...")
        logger.info(f"  学习率: {config.LEARNING_RATE}")
        logger.info(f"  迭代次数: {config.EPOCHS}")
        logger.info(f"  批次大小: {config.BATCH_SIZE}")
        logger.info("-" * 60)
        
        try:
            history = trainer.train(
                X_train, y_train,
                X_val, y_val,
                learning_rate=config.LEARNING_RATE,
                epochs=config.EPOCHS,
                batch_size=config.BATCH_SIZE,
                verbose=True,
                save_best=True,
                early_stopping=True
            )
        except Exception as e:
            logger.error(f"训练过程中出错: {e}")
            logger.debug(traceback.format_exc())
            return None
        
        if history is None:
            logger.error("训练失败，未返回训练历史")
            return None
        
        if dataset.get('test') is not None:
            try:
                X_test, y_test = dataset['test']
                logger.info("\n" + "=" * 60)
                logger.info("测试集评估:")
                logger.info("-" * 60)
                trainer.evaluate(X_test, y_test)
            except Exception as e:
                logger.warning(f"测试集评估失败: {e}")
        
        logger.info("\n" + "=" * 60)
        logger.info("训练完成!")
        logger.info(f"模型已保存到: {config.MODELS_DIR}")
        logger.info("=" * 60)
        
        return model, class_names
        
    except Exception as e:
        logger.error(f"训练模式发生意外错误: {e}")
        logger.debug(traceback.format_exc())
        return None

def predict_single(args):
    global logger
    logger.info("=" * 60)
    logger.info("交通标志识别系统 - 单张图像预测模式")
    logger.info("=" * 60)
    
    try:
        config = Config()
        config.create_dirs()
        
        logger.info(f"\n[1/3] 加载模型...")
        logger.info(f"  模型文件: {args.model}")
        
        try:
            inference_engine = InferenceEngine(model_path=args.model, config=config)
        except Exception as e:
            logger.error(f"推理引擎初始化失败: {e}")
            logger.debug(traceback.format_exc())
            return None
        
        if inference_engine.model is None:
            logger.error("模型加载失败")
            return None
        
        logger.info(f"\n[2/3] 识别图像...")
        logger.info(f"  图像文件: {args.image}")
        
        try:
            result = inference_engine.predict_single(args.image, return_probs=True)
        except Exception as e:
            logger.error(f"图像识别过程中出错: {e}")
            logger.debug(traceback.format_exc())
            return None
        
        if result is None:
            logger.error("识别失败")
            return None
        
        logger.info(f"\n[3/3] 识别结果:")
        logger.info("-" * 60)
        logger.info(f"  预测类别: {result['predicted_class']}")
        if result.get('class_name'):
            logger.info(f"  类别名称: {result['class_name']}")
        logger.info(f"  置信度: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
        
        if 'probabilities' in result:
            logger.info(f"\n  Top {args.top_k} 预测结果:")
            probs = result['probabilities']
            top_k_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:args.top_k]
            
            for i, idx in enumerate(top_k_indices):
                class_name = f"类别 {idx}"
                logger.info(f"    {i+1}. {class_name}: {probs[idx]:.4f} ({probs[idx]*100:.2f}%)")
        
        logger.info("=" * 60)
        
        if args.output:
            try:
                import json
                config.ensure_output_dir(args.output)
                with open(args.output, 'w', encoding='utf-8') as f:
                    json.dump(result, f, ensure_ascii=False, indent=2)
                logger.info(f"\n结果已保存到: {args.output}")
            except Exception as e:
                logger.error(f"保存结果失败: {e}")
        
        return result
        
    except Exception as e:
        logger.error(f"单张预测模式发生意外错误: {e}")
        logger.debug(traceback.format_exc())
        return None

def predict_batch(args):
    global logger
    logger.info("=" * 60)
    logger.info("交通标志识别系统 - 批量图像预测模式")
    logger.info("=" * 60)
    
    try:
        config = Config()
        config.create_dirs()
        
        logger.info(f"\n[1/3] 加载模型...")
        logger.info(f"  模型文件: {args.model}")
        
        try:
            inference_engine = InferenceEngine(model_path=args.model, config=config)
        except Exception as e:
            logger.error(f"推理引擎初始化失败: {e}")
            logger.debug(traceback.format_exc())
            return None
        
        if inference_engine.model is None:
            logger.error("模型加载失败")
            return None
        
        logger.info(f"\n[2/3] 批量识别图像...")
        logger.info(f"  图像目录: {args.image_dir}")
        
        try:
            results = inference_engine.predict_from_directory(args.image_dir, return_probs=True)
        except Exception as e:
            logger.error(f"批量识别过程中出错: {e}")
            logger.debug(traceback.format_exc())
            return None
        
        if results is None or len(results) == 0:
            logger.warning("没有识别到任何有效图像")
            return None
        
        logger.info(f"\n[3/3] 识别结果统计:")
        logger.info("-" * 60)
        logger.info(f"  总图像数: {len(results)}")
        
        class_counts = {}
        for result in results:
            class_idx = result['predicted_class']
            class_counts[class_idx] = class_counts.get(class_idx, 0) + 1
        
        logger.info(f"\n  各类别分布:")
        for class_idx, count in sorted(class_counts.items()):
            percentage = count / len(results) * 100
            logger.info(f"    类别 {class_idx}: {count} 张 ({percentage:.1f}%)")
        
        logger.info("=" * 60)
        
        if args.output:
            try:
                import json
                config.ensure_output_dir(args.output)
                output_data = {
                    'total_images': len(results),
                    'class_distribution': {str(k): v for k, v in class_counts.items()},
                    'results': results
                }
                with open(args.output, 'w', encoding='utf-8') as f:
                    json.dump(output_data, f, ensure_ascii=False, indent=2)
                logger.info(f"\n结果已保存到: {args.output}")
            except Exception as e:
                logger.error(f"保存结果失败: {e}")
        
        return results
        
    except Exception as e:
        logger.error(f"批量预测模式发生意外错误: {e}")
        logger.debug(traceback.format_exc())
        return None

def run_gui():
    global logger
    logger.info("启动图形用户界面...")
    try:
        from gui import main as gui_main
        gui_main()
    except Exception as e:
        logger.error(f"GUI 启动失败: {e}")
        logger.debug(traceback.format_exc())
        raise

def main():
    global logger
    
    try:
        args = parse_arguments()
        
        log_level_map = {
            'DEBUG': logging.DEBUG,
            'INFO': logging.INFO,
            'WARNING': logging.WARNING,
            'ERROR': logging.ERROR,
            'CRITICAL': logging.CRITICAL
        }
        log_level = log_level_map.get(args.log_level.upper(), logging.INFO)
        
        import logging
        console_output = not args.no_console_log
        logger = setup_logger(
            name='traffic_sign_recognition',
            log_level=log_level,
            console_output=console_output
        )
        
        config = Config()
        config.create_dirs()
        
        mode_count = sum([args.gui, args.train, args.predict, args.predict_batch])
        
        if mode_count == 0:
            if len(sys.argv) == 1:
                logger.info("\n" + "=" * 60)
                logger.info("交通标志识别系统 v1.0")
                logger.info("基于人工神经网络的交通标志识别系统")
                logger.info("=" * 60)
                logger.info("\n使用 --help 查看帮助信息")
                logger.info("使用 --gui 启动图形界面")
                logger.info("\n默认启动图形界面...\n")
                run_gui()
                return 0
            else:
                logger.error("请指定操作模式: --gui, --train, --predict, 或 --predict_batch")
                logger.error("注意: 这些参数是互斥的，只能选择其中一个")
                return 1
        
        if not validate_args(args):
            return 1
        
        if args.gui:
            run_gui()
        elif args.train:
            result = train_model(args)
            return 0 if result is not None else 1
        elif args.predict:
            result = predict_single(args)
            return 0 if result is not None else 1
        elif args.predict_batch:
            result = predict_batch(args)
            return 0 if result is not None else 1
        
        return 0
        
    except KeyboardInterrupt:
        if logger:
            logger.info("\n程序被用户中断")
        else:
            print("\n程序被用户中断")
        return 0
    except SystemExit as e:
        return e.code
    except Exception as e:
        if logger:
            logger.error(f"程序发生未预期的错误: {e}")
            logger.debug(traceback.format_exc())
        else:
            print(f"Error: {e}")
            print(traceback.format_exc())
        return 1

if __name__ == "__main__":
    sys.exit(main())
