import os
import itertools
from crossDomainTest5 import train_and_evaluate
from datetime import datetime
import traceback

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
    base_output_dir = "outputs_traverse1/semi_supervised"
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
    show_visualization = False
    
    # every combination
    total_combinations = len(categories)
    for target_idx, target_category in enumerate(categories):
        print(f"\nProcessing combination {target_idx + 1}/{total_combinations}")
        print(f"Target category: {target_category}")
        
        # target domain (unlabelled data)
        unlabeled_dirs = [
            os.path.join(base_dir, target_category, "images")
        ]
        
        # source domains (labelled data)
        labeled_dirs = []
        for category in categories:
            if category != target_category:
                labeled_dirs.append((
                    os.path.join(base_dir, category, "images"),
                    os.path.join(base_dir, category, "ground_truth")
                ))
        
        # output folder of the experiment
        experiment_dir = os.path.join(base_output_dir, f"combination_{target_idx + 1}_size_{len(categories)-1}")
        os.makedirs(experiment_dir, exist_ok=True)
        
        # test categories
        test_categories = get_test_categories(categories, target_category)
        
        # configuration and training summary of the experiment
        with open(os.path.join(experiment_dir, "combination_summary.txt"), "w") as f:
            f.write(f"Training summary of combination {target_idx + 1}\n")
            f.write("=" * 50 + "\n\n")
            
            f.write(f"Combination size: {len(categories) - 1}\n")
            f.write(f"Training categories: {', '.join([os.path.basename(os.path.dirname(d[0])) for d in labeled_dirs])}\n")
            f.write(f"Test categories: {target_category}\n\n")
        
        print("Starting training...")
        print(f"Source categories: {[os.path.basename(os.path.dirname(d[0])) for d in labeled_dirs]}")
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
                f.write("Status: success\n")
            
            # record the success
            with open(os.path.join(base_output_dir, "experiment_summary.txt"), "a") as f:
                f.write(f"Success: Target={target_category}\n")
                
        except Exception as e:
            # update the training summary
            with open(os.path.join(experiment_dir, "combination_summary.txt"), "a") as f:
                f.write(f"Status: failed\n")
                f.write(f"Error: {str(e)}\n")
                f.write("Error details:\n")
                f.write(traceback.format_exc())
                f.write("\n")
            
            # record the error
            print(f"Error in experiment with target category {target_category}:")
            print(str(e))
            with open(os.path.join(base_output_dir, "experiment_summary.txt"), "a") as f:
                f.write(f"Failed: Target={target_category}, Error={str(e)}\n")
            continue
    
    # save the overall training summary
    with open(os.path.join(base_output_dir, "training_summary.txt"), "w") as f:
        f.write("Semi-supervised training summary\n")
        f.write("=" * 50 + "\n\n")
        
        success_count = 0
        failed_count = 0
        
        for target_category in categories:
            summary_file = os.path.join(base_output_dir, f"target_{target_category}", "combination_summary.txt")
            if os.path.exists(summary_file):
                with open(summary_file, "r") as f_in:
                    content = f_in.read()
                    if "Status: success" in content:
                        success_count += 1
                    else:
                        failed_count += 1
        
        f.write(f"Total experiments: {len(categories)}\n")
        f.write(f"Succeeded: {success_count}\n")
        f.write(f"Failed: {failed_count}\n\n")
        
        # list every experiment
        for target_category in categories:
            f.write(f"Target category: {target_category}\n")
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