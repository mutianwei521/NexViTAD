import os
import itertools
from crossDomainTest5 import train_and_evaluate
from datetime import datetime
import traceback

def get_all_categories():
    """获取所有类别"""
    base_dir = "dataset/Train/mvtec_anomaly_detection"
    categories = [
        "bottle", "cable", "capsule", "carpet", "hazelnut", "leather",
        "metal_nut", "pill", "tile", "toothbrush", "transistor",
        "wood"
    ]
    return categories

def create_experiment_dirs():
    """创建实验输出目录"""
    base_output_dir = "outputs_traverse1/semi_supervised"
    os.makedirs(base_output_dir, exist_ok=True)
    return base_output_dir

def get_test_categories(all_categories, target_category):
    """获取测试类别（除目标类别外的所有类别）"""
    return [cat for cat in all_categories if cat != target_category]

def main():
    # 设置数据路径
    base_dir = "dataset/Train/mvtec_anomaly_detection"
    categories = get_all_categories()
    
    # 创建实验输出目录
    base_output_dir = create_experiment_dirs()
    
    # 保存实验配置
    with open(os.path.join(base_output_dir, "experiment_config.txt"), "w") as f:
        f.write("Experiment Configuration\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total categories: {len(categories)}\n")
        f.write(f"Categories: {', '.join(categories)}\n\n")
    
    # 训练参数
    num_epochs = 50
    batch_size = 1
    export_interval = 10
    show_visualization = False
    
    # 遍历所有可能的组合
    total_combinations = len(categories)
    for target_idx, target_category in enumerate(categories):
        print(f"\nProcessing combination {target_idx + 1}/{total_combinations}")
        print(f"Target category: {target_category}")
        
        # 设置目标域（无标签数据）
        unlabeled_dirs = [
            os.path.join(base_dir, target_category, "images")
        ]
        
        # 设置源域（有标签数据）
        labeled_dirs = []
        for category in categories:
            if category != target_category:
                labeled_dirs.append((
                    os.path.join(base_dir, category, "images"),
                    os.path.join(base_dir, category, "ground_truth")
                ))
        
        # 创建当前实验的输出目录
        experiment_dir = os.path.join(base_output_dir, f"combination_{target_idx + 1}_size_{len(categories)-1}")
        os.makedirs(experiment_dir, exist_ok=True)
        
        # 获取测试类别
        test_categories = get_test_categories(categories, target_category)
        
        # 保存当前实验的配置和训练总结
        with open(os.path.join(experiment_dir, "combination_summary.txt"), "w") as f:
            f.write(f"组合 {target_idx + 1} 训练总结\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"组合大小: {len(categories) - 1}\n")
            f.write(f"训练类别: {', '.join([os.path.basename(os.path.dirname(d[0])) for d in labeled_dirs])}\n")
            f.write(f"测试类别: {target_category}\n\n")
        
        print("Starting training...")
        print(f"Source categories: {[os.path.basename(os.path.dirname(d[0])) for d in labeled_dirs]}")
        print(f"Target category: {target_category}")
        
        try:
            # 开始训练
            train_and_evaluate(
                target_dirs=labeled_dirs,
                unlabeled_dirs=unlabeled_dirs,
                num_epochs=num_epochs,
                batch_size=batch_size,
                export_interval=export_interval,
                show_visualization=show_visualization
            )
            
            # 更新训练总结
            with open(os.path.join(experiment_dir, "combination_summary.txt"), "a") as f:
                f.write("状态: success\n")
            
            # 记录成功
            with open(os.path.join(base_output_dir, "experiment_summary.txt"), "a") as f:
                f.write(f"Success: Target={target_category}\n")
                
        except Exception as e:
            # 更新训练总结
            with open(os.path.join(experiment_dir, "combination_summary.txt"), "a") as f:
                f.write(f"状态: failed\n")
                f.write(f"错误: {str(e)}\n")
                f.write("错误详情:\n")
                f.write(traceback.format_exc())
                f.write("\n")
            
            # 记录错误
            print(f"Error in experiment with target category {target_category}:")
            print(str(e))
            with open(os.path.join(base_output_dir, "experiment_summary.txt"), "a") as f:
                f.write(f"Failed: Target={target_category}, Error={str(e)}\n")
            continue
    
    # 保存总体训练总结
    with open(os.path.join(base_output_dir, "training_summary.txt"), "w") as f:
        f.write("半监督学习训练总结\n")
        f.write("=" * 50 + "\n\n")
        
        success_count = 0
        failed_count = 0
        
        for target_category in categories:
            summary_file = os.path.join(base_output_dir, f"target_{target_category}", "combination_summary.txt")
            if os.path.exists(summary_file):
                with open(summary_file, "r") as f_in:
                    content = f_in.read()
                    if "状态: success" in content:
                        success_count += 1
                    else:
                        failed_count += 1
        
        f.write(f"总实验数: {len(categories)}\n")
        f.write(f"成功: {success_count}\n")
        f.write(f"失败: {failed_count}\n\n")
        
        # 列出所有实验
        for target_category in categories:
            f.write(f"目标类别: {target_category}\n")
            f.write("-" * 30 + "\n")
            
            summary_file = os.path.join(base_output_dir, f"target_{target_category}", "combination_summary.txt")
            if os.path.exists(summary_file):
                with open(summary_file, "r") as f_in:
                    f.write(f_in.read())
            f.write("\n")
    
    print("\nAll experiments completed!")
    print(f"Results saved in: {base_output_dir}")

if __name__ == "__main__":
    main() 