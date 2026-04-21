import argparse
import os
import sys

from config import Config
from data_loader import DataLoader
from data_augmentation import DataAugmentation
from neural_network import NeuralNetwork
from trainer import Trainer
from inference import InferenceEngine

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
        '''
    )
    
    parser.add_argument('--gui', action='store_true', help='启动图形用户界面')
    
    parser.add_argument('--train', action='store_true', help='训练模式')
    parser.add_argument('--predict', action='store_true', help='单张图像预测模式')
    parser.add_argument('--predict_batch', action='store_true', help='批量图像预测模式')
    
    parser.add_argument('--data_dir', type=str, help='数据集目录路径')
    parser.add_argument('--model', type=str, help='模型文件路径')
    parser.add_argument('--image', type=str, help='单张图像路径')
    parser.add_argument('--image_dir', type=str, help='图像目录路径')
    
    parser.add_argument('--epochs', type=int, default=100, help='训练迭代次数 (默认: 100)')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='学习率 (默认: 0.001)')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小 (默认: 32)')
    parser.add_argument('--hidden_layers', type=str, default='256,128,64', 
                        help='隐藏层结构，逗号分隔 (默认: 256,128,64)')
    parser.add_argument('--augmentation', action='store_true', default=True, 
                        help='启用数据增强 (默认: 启用)')
    parser.add_argument('--no_augmentation', action='store_false', dest='augmentation',
                        help='禁用数据增强')
    
    parser.add_argument('--output', type=str, help='输出结果文件路径')
    parser.add_argument('--top_k', type=int, default=5, help='显示前K个预测结果 (默认: 5)')
    
    return parser.parse_args()

def train_model(args):
    print("=" * 60)
    print("交通标志识别系统 - 训练模式")
    print("=" * 60)
    
    config = Config()
    config.create_dirs()
    
    if args.learning_rate:
        config.LEARNING_RATE = args.learning_rate
    if args.epochs:
        config.EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    if args.hidden_layers:
        config.HIDDEN_LAYERS = [int(x.strip()) for x in args.hidden_layers.split(',')]
    if args.augmentation is not None:
        config.AUGMENTATION_ENABLED = args.augmentation
    
    if args.data_dir:
        data_dir = args.data_dir
    else:
        data_dir = config.RAW_DATA_DIR
    
    if not os.path.exists(data_dir):
        print(f"错误: 数据集目录不存在: {data_dir}")
        sys.exit(1)
    
    print(f"\n[1/4] 加载数据集...")
    print(f"  数据集目录: {data_dir}")
    
    data_loader = DataLoader(config)
    dataset, class_names, input_shape = data_loader.load_and_prepare_dataset(
        data_dir, one_hot=True
    )
    
    if dataset is None:
        print("错误: 无法加载数据集")
        sys.exit(1)
    
    print(f"  类别数量: {len(class_names)}")
    for key in dataset:
        if dataset[key] is not None:
            X, y = dataset[key]
            print(f"  {key.upper()}集: {len(X)} 样本")
    
    if config.AUGMENTATION_ENABLED:
        print(f"\n[2/4] 应用数据增强...")
        data_augmentation = DataAugmentation(config)
        dataset = data_augmentation.augment_dataset(dataset, augmentation_factor=2)
    
    print(f"\n[3/4] 初始化神经网络...")
    print(f"  输入大小: {input_shape}")
    print(f"  隐藏层: {config.HIDDEN_LAYERS}")
    print(f"  输出类别数: {len(class_names)}")
    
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
    
    X_val, y_val = dataset.get('val', (None, None))
    
    print(f"\n[4/4] 开始训练...")
    print(f"  学习率: {config.LEARNING_RATE}")
    print(f"  迭代次数: {config.EPOCHS}")
    print(f"  批次大小: {config.BATCH_SIZE}")
    print("-" * 60)
    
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
    
    if dataset.get('test') is not None:
        X_test, y_test = dataset['test']
        print("\n" + "=" * 60)
        print("测试集评估:")
        print("-" * 60)
        trainer.evaluate(X_test, y_test)
    
    print("\n" + "=" * 60)
    print("训练完成!")
    print(f"模型已保存到: {config.MODELS_DIR}")
    print("=" * 60)
    
    return model, class_names

def predict_single(args):
    print("=" * 60)
    print("交通标志识别系统 - 单张图像预测模式")
    print("=" * 60)
    
    config = Config()
    
    if not args.model:
        print("错误: 请提供模型文件路径 (--model)")
        sys.exit(1)
    
    if not args.image:
        print("错误: 请提供图像路径 (--image)")
        sys.exit(1)
    
    if not os.path.exists(args.model):
        print(f"错误: 模型文件不存在: {args.model}")
        sys.exit(1)
    
    if not os.path.exists(args.image):
        print(f"错误: 图像文件不存在: {args.image}")
        sys.exit(1)
    
    print(f"\n[1/3] 加载模型...")
    print(f"  模型文件: {args.model}")
    
    inference_engine = InferenceEngine(model_path=args.model, config=config)
    
    print(f"\n[2/3] 识别图像...")
    print(f"  图像文件: {args.image}")
    
    result = inference_engine.predict_single(args.image, return_probs=True)
    
    if result is None:
        print("错误: 识别失败")
        sys.exit(1)
    
    print(f"\n[3/3] 识别结果:")
    print("-" * 60)
    print(f"  预测类别: {result['predicted_class']}")
    if result.get('class_name'):
        print(f"  类别名称: {result['class_name']}")
    print(f"  置信度: {result['confidence']:.4f} ({result['confidence']*100:.2f}%)")
    
    if 'probabilities' in result:
        print(f"\n  Top {args.top_k} 预测结果:")
        probs = result['probabilities']
        top_k_indices = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)[:args.top_k]
        
        for i, idx in enumerate(top_k_indices):
            class_name = f"类别 {idx}"
            print(f"    {i+1}. {class_name}: {probs[idx]:.4f} ({probs[idx]*100:.2f}%)")
    
    print("=" * 60)
    
    if args.output:
        import json
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {args.output}")
    
    return result

def predict_batch(args):
    print("=" * 60)
    print("交通标志识别系统 - 批量图像预测模式")
    print("=" * 60)
    
    config = Config()
    
    if not args.model:
        print("错误: 请提供模型文件路径 (--model)")
        sys.exit(1)
    
    if not args.image_dir:
        print("错误: 请提供图像目录路径 (--image_dir)")
        sys.exit(1)
    
    if not os.path.exists(args.model):
        print(f"错误: 模型文件不存在: {args.model}")
        sys.exit(1)
    
    if not os.path.exists(args.image_dir):
        print(f"错误: 图像目录不存在: {args.image_dir}")
        sys.exit(1)
    
    print(f"\n[1/3] 加载模型...")
    print(f"  模型文件: {args.model}")
    
    inference_engine = InferenceEngine(model_path=args.model, config=config)
    
    print(f"\n[2/3] 批量识别图像...")
    print(f"  图像目录: {args.image_dir}")
    
    results = inference_engine.predict_from_directory(args.image_dir, return_probs=True)
    
    if results is None or len(results) == 0:
        print("错误: 没有识别到任何图像")
        sys.exit(1)
    
    print(f"\n[3/3] 识别结果统计:")
    print("-" * 60)
    print(f"  总图像数: {len(results)}")
    
    class_counts = {}
    for result in results:
        class_idx = result['predicted_class']
        class_counts[class_idx] = class_counts.get(class_idx, 0) + 1
    
    print(f"\n  各类别分布:")
    for class_idx, count in sorted(class_counts.items()):
        percentage = count / len(results) * 100
        print(f"    类别 {class_idx}: {count} 张 ({percentage:.1f}%)")
    
    print("=" * 60)
    
    if args.output:
        import json
        output_data = {
            'total_images': len(results),
            'class_distribution': class_counts,
            'results': results
        }
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"\n结果已保存到: {args.output}")
    
    return results

def run_gui():
    print("启动图形用户界面...")
    from gui import main as gui_main
    gui_main()

def main():
    args = parse_arguments()
    
    if len(sys.argv) == 1:
        print("\n" + "=" * 60)
        print("交通标志识别系统 v1.0")
        print("基于人工神经网络的交通标志识别系统")
        print("=" * 60)
        print("\n使用 --help 查看帮助信息")
        print("使用 --gui 启动图形界面")
        print("\n默认启动图形界面...\n")
        run_gui()
        return
    
    if args.gui:
        run_gui()
        return
    
    if args.train:
        train_model(args)
    elif args.predict:
        predict_single(args)
    elif args.predict_batch:
        predict_batch(args)
    else:
        print("错误: 请指定操作模式 (--train, --predict, --predict_batch, 或 --gui)")
        sys.exit(1)

if __name__ == "__main__":
    main()
