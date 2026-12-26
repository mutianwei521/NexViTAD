import os
import itertools
import traceback
import random
import argparse
VISA_DIR = os.environ.get('VISA_TRAIN_DIR', os.path.join('dataset', 'Train', 'VisA'))   # <object>/Data/Images/Anomaly, <object>/Data/Masks/Anomaly
from crossDomainTestVisa import train_and_evaluate

def get_mvtec_categories():
    """
    获取MVTec数据集中的所有类别
    """
    mvtec_dir = VISA_DIR
    categories = []
    
    for item in os.listdir(mvtec_dir):
        item_path = os.path.join(mvtec_dir, item)
        if os.path.isdir(item_path):
            # 检查是否包含必要的子目录
            if os.path.exists(os.path.join(item_path, 'Data', 'Images', 'Anomaly')) and \
               os.path.exists(os.path.join(item_path, 'Data', 'Masks', 'Anomaly')):
                categories.append(item)
    
    return sorted(categories)

def create_target_dirs(categories):
    """
    为选定的类别创建目标目录列表
    
    Args:
        categories: 类别名称列表
    """
    target_dirs = []
    for category in categories:
        img_dir = os.path.join(VISA_DIR, category, "Data", "Images", "Anomaly")
        mask_dir = os.path.join(VISA_DIR, category, "Data", "Masks", "Anomaly")
        target_dirs.append((img_dir, mask_dir))
    return target_dirs

def get_test_categories(all_categories, selected_categories):
    """
    获取未选择的类别作为测试数据
    
    Args:
        all_categories: 所有类别列表
        selected_categories: 已选择的类别列表
    """
    return list(set(all_categories) - set(selected_categories))

def train_all_combinations(show_visualization=True):
    """
    训练所有可能的类别组合（8-11个类别）
    
    Args:
        show_visualization: 是否显示训练过程中的可视化图像
    """
    # 获取所有类别
    all_categories = get_mvtec_categories()
    print(f"找到 {len(all_categories)} 个类别: {all_categories}")
    
    if len(all_categories) < 8:
        print(f"错误：数据集中的类别数量（{len(all_categories)}）少于所需的最小类别数（8）")
        return
    
    # 创建输出目录
    output_dir = "outputs_traverse2/mvtec_combinations"
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存所有组合的评估结果
    all_results = []
    
    # 对每个组合大小进行训练（8-11个类别）
    for n in range(8, min(12, len(all_categories) + 1)):
        print(f"\n训练 {n} 个类别的组合...")
        
        # 获取所有可能的组合
        all_combinations = list(itertools.combinations(all_categories, n))
        print(f"共有 {len(all_combinations)} 种组合")
        
        # 随机选择20种组合（如果总数小于20，则全部选择）
        num_combinations = min(20, len(all_combinations))
        selected_combinations = random.sample(all_combinations, num_combinations)
        print(f"随机选择 {num_combinations} 种组合进行训练")
        
        # 训练每个组合
        for i, combo in enumerate(selected_combinations):
            print(f"\n训练组合 {i+1}/{num_combinations}: {combo}")
            
            # 获取测试类别
            test_categories = get_test_categories(all_categories, combo)
            
            # 创建目标目录列表
            target_dirs = create_target_dirs(combo)
            
            # 创建组合特定的输出目录
            combo_dir = os.path.join(output_dir, f"combination_{i+1}_size_{n}")
            os.makedirs(combo_dir, exist_ok=True)
            
            # 训练模型
            try:
                train_and_evaluate(
                    target_dirs=target_dirs,
                    num_epochs=50,
                    batch_size=1,
                    export_interval=10,
                    show_visualization=show_visualization
                )
                
                # 记录结果
                result = {
                    'combination': combo,
                    'size': n,
                    'status': 'success',
                    'test_categories': test_categories
                }
            except Exception as e:
                print(f"训练失败: {str(e)}")
                print("错误详情:")
                print(traceback.format_exc())
                result = {
                    'combination': combo,
                    'size': n,
                    'status': 'failed',
                    'error': str(e),
                    'traceback': traceback.format_exc(),
                    'test_categories': test_categories
                }
            
            all_results.append(result)
            
            # 为每个组合创建单独的总结文件
            with open(os.path.join(combo_dir, 'combination_summary.txt'), 'w') as f:
                f.write(f"组合 {i+1} 训练总结\n")
                f.write("=" * 50 + "\n\n")
                
                f.write(f"组合大小: {n}\n")
                f.write(f"训练类别: {', '.join(combo)}\n")
                f.write(f"测试类别: {', '.join(test_categories)}\n\n")
                
                f.write(f"状态: {result['status']}\n")
                if result['status'] == 'failed':
                    f.write(f"错误: {result['error']}\n")
                    f.write("错误详情:\n")
                    f.write(result['traceback'])
                    f.write("\n")
    
    # 保存总体训练总结
    with open(os.path.join(output_dir, 'training_summary.txt'), 'w') as f:
        f.write("MVTec数据集组合训练总结（8-11个类别）\n")
        f.write("=" * 50 + "\n\n")
        
        # 按组合大小分组
        for n in range(11, min(12, len(all_categories) + 1)):
            f.write(f"\n{n} 个类别的组合:\n")
            f.write("-" * 30 + "\n")
            
            # 获取该大小的所有组合
            size_results = [r for r in all_results if r['size'] == n]
            
            # 统计成功和失败的数量
            success_count = sum(1 for r in size_results if r['status'] == 'success')
            failed_count = len(size_results) - success_count
            
            f.write(f"总组合数: {len(size_results)}\n")
            f.write(f"成功: {success_count}\n")
            f.write(f"失败: {failed_count}\n\n")
            
            # 列出所有组合
            for i, result in enumerate(size_results):
                f.write(f"组合 {i+1}:\n")
                f.write(f"训练类别: {', '.join(result['combination'])}\n")
                f.write(f"测试类别: {', '.join(result['test_categories'])}\n")
                f.write(f"状态: {result['status']}\n")
                if result['status'] == 'failed':
                    f.write(f"错误: {result['error']}\n")
                    f.write("错误详情:\n")
                    f.write(result['traceback'])
                    f.write("\n")
                f.write("\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='训练MVTec数据集的不同类别组合')
    parser.add_argument('--no-visualization', action='store_true',
                      help='禁用训练过程中的可视化显示')
    args = parser.parse_args()
    
    # train_all_combinations(show_visualization=not args.no_visualization) 
    train_all_combinations(show_visualization=False) 