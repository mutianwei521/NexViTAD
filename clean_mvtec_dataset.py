import os
import shutil

def delete_hidden_files(directory):
    """
    Recursively delete every file and folder whose name starts with '.', in the directory and below

    Args:
        directory: the directory to clean
    """
    for root, dirs, files in os.walk(directory, topdown=False):
        # first the files
        for file in files:
            if file.startswith('.'):
                file_path = os.path.join(root, file)
                os.remove(file_path)
                print(f"Deleted hidden file: {file_path}")
        
        # then the folders
        for dir_name in dirs:
            if dir_name.startswith('.'):
                dir_path = os.path.join(root, dir_name)
                shutil.rmtree(dir_path)
                print(f"Deleted hidden folder: {dir_path}")

def clean_mvtec_dataset(root_dir):
    """
    Clean the MVTec-AD copy:
    1. keep only ground_truth and images in every category folder
    2. recursively delete every file and folder whose name starts with '.'
    3. delete the images whose name contains 'good'

    Args:
        root_dir: root folder of the MVTec-AD copy
    """
    # every category folder
    for category in os.listdir(root_dir):
        category_path = os.path.join(root_dir, category)
        
        # only folders
        if not os.path.isdir(category_path):
            continue
            
        print(f"\nProcessing category: {category}")
        
        # recursively delete all hidden files and folders
        delete_hidden_files(category_path)
        
        # every file and folder of the category
        for item in os.listdir(category_path):
            item_path = os.path.join(category_path, item)
            
            # delete everything that is neither ground_truth nor images
            if item not in ['ground_truth', 'images']:
                if os.path.isfile(item_path):
                    os.remove(item_path)
                    print(f"Deleted file: {item_path}")
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                    print(f"Deleted folder: {item_path}")
                continue
            
            # in the images folder, delete the files whose name contains 'good'
            if item == 'images':
                images_dir = item_path
                for image_file in os.listdir(images_dir):
                    if 'good' in image_file.lower():
                        image_path = os.path.join(images_dir, image_file)
                        os.remove(image_path)
                        print(f"Deleted good image: {image_path}")

def main():
    # folder of the MVTec-AD copy
    mvtec_dir = "dataset/Train/mvtec_anomaly_detection"
    
    # check that the folder exists
    if not os.path.exists(mvtec_dir):
        print(f"Error: folder {mvtec_dir} does not exist!")
        return
    
    print("Cleaning the MVTec-AD copy...")
    clean_mvtec_dataset(mvtec_dir)
    print("\nCleaning finished!")

if __name__ == "__main__":
    main() 