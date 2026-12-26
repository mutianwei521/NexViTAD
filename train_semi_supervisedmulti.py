import os
import itertools
from crossDomainTest6 import train_and_evaluate
from datetime import datetime
import traceback
import random

def get_all_categories():
    """List every category"""
    base_dir = "dataset/Train/mvtec_anomaly_detection"
    categories = [
        "bottle", "cable", "capsule", "carpet", "hazelnut", "leather",
        "metal_nut", "pill", "tile", "toothbrush", "transistor",
        "wood"
    ]
    return categories

def create_experiment_dirs():
    """Create the output folder of the experiments"""
    base_output_dir = "outputs_traverse3/semi_supervised"
    os.makedirs(base_output_dir, exist_ok=True)
    return base_output_dir

def get_test_categories(all_categories, target_category):
    """The test categories (every category except the target)"""
    return [cat for cat in all_categories if cat != target_category]

def main():
    # data paths
    base_dir = "dataset/Train/mvtec_anomaly_detection"
    categories = get_all_categories()
    
    # output folder of the experiments
    base_output_dir = create_experiment_dirs()
    
    # experiment configuration
    with open(os.path.join(base_output_dir, "experiment_config.txt"), "w") as f:
        f.write("Experiment Configuration\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Total categories: {len(categories)}\n")
        f.write(f"Categories: {', '.join(categories)}\n\n")
    
    # training parameters
    num_epochs = 50
    batch_size = 1
    export_interval = 10
    show_visualization = True
    
    source_num_list = [8, 9, 10]  # number of source categories
    num_trials = 20  # random draws per number of source categories
    
    for target_idx, target_category in enumerate(categories):
        print(f"\nTarget category: {target_category}")
        
        # categories that can be sources (without the target category)
        available_source_categories = [cat for cat in categories if cat != target_category]
        
        for source_num in source_num_list:
            for trial in range(num_trials):
                # draw the source categories at random
                sampled_source_categories = random.sample(available_source_categories, source_num)
                
                # source domains (labelled data)
                labeled_dirs = [
                    (
                        os.path.join(base_dir, category, "images"),
                        os.path.join(base_dir, category, "ground_truth")
                    ) for category in sampled_source_categories
                ]
                
                # target categories (the categories that were not drawn)
                target_categories = [cat for cat in available_source_categories if cat not in sampled_source_categories]
                # target domain (unlabelled data)
                unlabeled_dirs = [os.path.join(base_dir, cat, "images") for cat in target_categories]
                
                # output folder of the experiment
                experiment_dir = os.path.join(
                    base_output_dir,
                    f"combination_{trial+1}_size_{source_num}"
                )
                os.makedirs(experiment_dir, exist_ok=True)
                
                # configuration and training summary of the experiment
                with open(os.path.join(experiment_dir, "combination_summary.txt"), "w") as f:
                    f.write("Training summary of combination 12\n")
                    f.write("=" * 50 + "\n\n")
                    f.write(f"Combination size: {source_num}\n")
                    f.write(f"Training categories: {', '.join(sampled_source_categories)}\n")
                    # the held-out category and the categories that were not drawn together
                    test_categories = [target_category] + target_categories
                    f.write(f"Test categories: {', '.join(test_categories)}\n\n")
                    f.write("Status: pending\n\n")
                
                print(f"\n[Trial {trial+1}/20] Source num: {source_num}")
                print(f"Source categories: {sampled_source_categories}")
                print(f"Target category: {target_category}")
                
                try:
                    # train
                    train_and_evaluate(
                        target_dirs=labeled_dirs,
                        unlabeled_dirs=unlabeled_dirs,
                        num_epochs=num_epochs,
                        batch_size=batch_size,
                        export_interval=export_interval,
                        show_visualization=show_visualization
                    )
                    
                    # update the training summary
                    with open(os.path.join(experiment_dir, "combination_summary.txt"), "a") as f:
                        f.write("Status: success\n\n")
                    
                    # record the success
                    with open(os.path.join(base_output_dir, "experiment_summary.txt"), "a") as f:
                        f.write(f"Success: Target={target_category}, SourceNum={source_num}, Trial={trial+1}\n")
                        
                except Exception as e:
                    # update the training summary
                    with open(os.path.join(experiment_dir, "combination_summary.txt"), "a") as f:
                        f.write("Status: failed\n")
                        f.write(f"Error: {str(e)}\n")
                        f.write("Error details:\n")
                        f.write(traceback.format_exc())
                        f.write("\n")
                    
                    # record the error
                    print(f"Error in experiment with target category {target_category}, source_num {source_num}, trial {trial+1}:")
                    print(str(e))
                    with open(os.path.join(base_output_dir, "experiment_summary.txt"), "a") as f:
                        f.write(f"Failed: Target={target_category}, SourceNum={source_num}, Trial={trial+1}, Error={str(e)}\n")
                    continue
    
    print("\nAll experiments completed!")
    print(f"Results saved in: {base_output_dir}")

if __name__ == "__main__":
    main() 