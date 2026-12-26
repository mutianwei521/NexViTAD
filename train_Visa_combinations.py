import os
import itertools
import traceback
import random
import argparse
VISA_DIR = os.environ.get('VISA_TRAIN_DIR', os.path.join('dataset', 'Train', 'VisA'))   # <object>/Data/Images/Anomaly, <object>/Data/Masks/Anomaly
from crossDomainTestVisa import train_and_evaluate

def get_mvtec_categories():
    """
    List every category of the dataset
    """
    mvtec_dir = VISA_DIR
    categories = []
    
    for item in os.listdir(mvtec_dir):
        item_path = os.path.join(mvtec_dir, item)
        if os.path.isdir(item_path):
            # check that the required sub-folders exist
            if os.path.exists(os.path.join(item_path, 'Data', 'Images', 'Anomaly')) and \
               os.path.exists(os.path.join(item_path, 'Data', 'Masks', 'Anomaly')):
                categories.append(item)
    
    return sorted(categories)

def create_target_dirs(categories):
    """
    Create the list of domain folders of the selected categories

    Args:
        categories: list of category names
    """
    target_dirs = []
    for category in categories:
        img_dir = os.path.join(VISA_DIR, category, "Data", "Images", "Anomaly")
        mask_dir = os.path.join(VISA_DIR, category, "Data", "Masks", "Anomaly")
        target_dirs.append((img_dir, mask_dir))
    return target_dirs

def get_test_categories(all_categories, selected_categories):
    """
    The categories that were not selected serve as test data

    Args:
        all_categories: list of all categories
        selected_categories: list of the selected categories
    """
    return list(set(all_categories) - set(selected_categories))

def train_all_combinations(show_visualization=True):
    """
    Train every combination of categories (8-11 categories)

    Args:
        show_visualization: whether to show the training images
    """
    # all categories
    all_categories = get_mvtec_categories()
    print(f"Found {len(all_categories)} categories: {all_categories}")
    
    if len(all_categories) < 8:
        print(f"Error: the dataset has {len(all_categories)} categories, fewer than the minimum of 8")
        return
    
    # create the output folder
    output_dir = "outputs_traverse2/mvtec_combinations"
    os.makedirs(output_dir, exist_ok=True)
    
    # evaluation results of every combination
    all_results = []
    
    # train for every combination size (8-11 categories)
    for n in range(8, min(12, len(all_categories) + 1)):
        print(f"\nTraining the combinations of {n} categories...")
        
        # every combination
        all_combinations = list(itertools.combinations(all_categories, n))
        print(f"{len(all_combinations)} combinations")
        
        # draw 20 combinations at random (all of them if there are fewer)
        num_combinations = min(20, len(all_combinations))
        selected_combinations = random.sample(all_combinations, num_combinations)
        print(f"{num_combinations} combinations drawn for training")
        
        # train every combination
        for i, combo in enumerate(selected_combinations):
            print(f"\nTraining combination {i+1}/{num_combinations}: {combo}")
            
            # test categories
            test_categories = get_test_categories(all_categories, combo)
            
            # list of domain folders
            target_dirs = create_target_dirs(combo)
            
            # output folder of the combination
            combo_dir = os.path.join(output_dir, f"combination_{i+1}_size_{n}")
            os.makedirs(combo_dir, exist_ok=True)
            
            # train the model
            try:
                train_and_evaluate(
                    target_dirs=target_dirs,
                    num_epochs=50,
                    batch_size=1,
                    export_interval=10,
                    show_visualization=show_visualization
                )
                
                # record the result
                result = {
                    'combination': combo,
                    'size': n,
                    'status': 'success',
                    'test_categories': test_categories
                }
            except Exception as e:
                print(f"Training failed: {str(e)}")
                print("Error details:")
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
            
            # one summary file per combination
            with open(os.path.join(combo_dir, 'combination_summary.txt'), 'w') as f:
                f.write(f"Training summary of combination {i+1}\n")
                f.write("=" * 50 + "\n\n")
                
                f.write(f"Combination size: {n}\n")
                f.write(f"Training categories: {', '.join(combo)}\n")
                f.write(f"Test categories: {', '.join(test_categories)}\n\n")
                
                f.write(f"Status: {result['status']}\n")
                if result['status'] == 'failed':
                    f.write(f"Error: {result['error']}\n")
                    f.write("Error details:\n")
                    f.write(result['traceback'])
                    f.write("\n")
    
    # save the overall training summary
    with open(os.path.join(output_dir, 'training_summary.txt'), 'w') as f:
        f.write("Training summary of the category combinations (8-11 categories)\n")
        f.write("=" * 50 + "\n\n")
        
        # group by combination size
        for n in range(11, min(12, len(all_categories) + 1)):
            f.write(f"\nCombinations of {n} categories:\n")
            f.write("-" * 30 + "\n")
            
            # every combination of that size
            size_results = [r for r in all_results if r['size'] == n]
            
            # count the successes and the failures
            success_count = sum(1 for r in size_results if r['status'] == 'success')
            failed_count = len(size_results) - success_count
            
            f.write(f"Total combinations: {len(size_results)}\n")
            f.write(f"Succeeded: {success_count}\n")
            f.write(f"Failed: {failed_count}\n\n")
            
            # list every combination
            for i, result in enumerate(size_results):
                f.write(f"Combination {i+1}:\n")
                f.write(f"Training categories: {', '.join(result['combination'])}\n")
                f.write(f"Test categories: {', '.join(result['test_categories'])}\n")
                f.write(f"Status: {result['status']}\n")
                if result['status'] == 'failed':
                    f.write(f"Error: {result['error']}\n")
                    f.write("Error details:\n")
                    f.write(result['traceback'])
                    f.write("\n")
                f.write("\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train the combinations of categories')
    parser.add_argument('--no-visualization', action='store_true',
                      help='do not show the training images')
    args = parser.parse_args()
    
    # train_all_combinations(show_visualization=not args.no_visualization) 
    train_all_combinations(show_visualization=False) 