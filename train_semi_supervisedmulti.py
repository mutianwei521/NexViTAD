import os
import itertools
from crossDomainTest6 import train_and_evaluate
from datetime import datetime
import traceback
import random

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
    base_output_dir = "outputs_traverse3/semi_supervised"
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
    show_visualization = True
    
    source_num_list = [8, 9, 10]  # 源域类别数目
    num_trials = 20  # 每种源域类别数目随机采样次数
    
    for target_idx, target_category in enumerate(categories):
        print(f"\nTarget category: {target_category}")
        
        # 可选的源域类别（去除目标类别）
        available_source_categories = [cat for cat in categories if cat != target_category]
        
        for source_num in source_num_list:
            for trial in range(num_trials):
                # 随机采样源域类别
                sampled_source_categories = random.sample(available_source_categories, source_num)
                
                # 设置源域（有标签数据）
                labeled_dirs = [
                    (
                        os.path.join(base_dir, category, "images"),
                        os.path.join(base_dir, category, "ground_truth")
                    ) for category in sampled_source_categories
                ]
                
                # 计算目标域类别（剩余未被选中的类别）
                target_categories = [cat for cat in available_source_categories if cat not in sampled_source_categories]
                # 设置目标域（无标签数据）
                unlabeled_dirs = [os.path.join(base_dir, cat, "images") for cat in target_categories]
                
                # 创建当前实验的输出目录
                experiment_dir = os.path.join(
                    base_output_dir,
                    f"combination_{trial+1}_size_{source_num}"
                )
                os.makedirs(experiment_dir, exist_ok=True)
                
                # 保存当前实验的配置和训练总结
                with open(os.path.join(experiment_dir, "combination_summary.txt"), "w") as f:
                    f.write("组合 12 训练总结\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(f"组合大小: {source_num}\n")
                    f.write(f"训练类别: {', '.join(sampled_source_categories)}\n")
                    # 合并目标类别和目标域类别
                    test_categories = [target_category] + target_categories
                    f.write(f"测试类别: {', '.join(test_categories)}\n\n")
                    f.write("状态: pending\n\n")
                
                print(f"\n[Trial {trial+1}/20] Source num: {source_num}")
                print(f"Source categories: {sampled_source_categories}")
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
                        f.write("状态: success\n\n")
                    
                    # 记录成功
                    with open(os.path.join(base_output_dir, "experiment_summary.txt"), "a") as f:
                        f.write(f"Success: Target={target_category}, SourceNum={source_num}, Trial={trial+1}\n")
                        
                except Exception as e:
                    # 更新训练总结
                    with open(os.path.join(experiment_dir, "combination_summary.txt"), "a") as f:
                        f.write("状态: failed\n")
                        f.write(f"错误: {str(e)}\n")
                        f.write("错误详情:\n")
                        f.write(traceback.format_exc())
                        f.write("\n")
                    
                    # 记录错误
                    print(f"Error in experiment with target category {target_category}, source_num {source_num}, trial {trial+1}:")
                    print(str(e))
                    with open(os.path.join(base_output_dir, "experiment_summary.txt"), "a") as f:
                        f.write(f"Failed: Target={target_category}, SourceNum={source_num}, Trial={trial+1}, Error={str(e)}\n")
                    continue
    
    print("\nAll experiments completed!")
    print(f"Results saved in: {base_output_dir}")

if __name__ == "__main__":
    main() 