import os
import shutil

def delete_hidden_files(directory):
    """
    递归删除目录及其子目录中所有以.开头的文件和文件夹
    
    Args:
        directory: 要处理的目录路径
    """
    for root, dirs, files in os.walk(directory, topdown=False):
        # 首先处理文件
        for file in files:
            if file.startswith('.'):
                file_path = os.path.join(root, file)
                os.remove(file_path)
                print(f"删除隐藏文件: {file_path}")
        
        # 然后处理目录
        for dir_name in dirs:
            if dir_name.startswith('.'):
                dir_path = os.path.join(root, dir_name)
                shutil.rmtree(dir_path)
                print(f"删除隐藏目录: {dir_path}")

def clean_mvtec_dataset(root_dir):
    """
    清理MVTec数据集：
    1. 只保留每个子文件夹下的ground_truth和images
    2. 递归删除所有以.开头的文件和文件夹
    3. 删除images文件夹中带有'good'的文件
    
    Args:
        root_dir: MVTec数据集的根目录
    """
    # 遍历所有子文件夹
    for category in os.listdir(root_dir):
        category_path = os.path.join(root_dir, category)
        
        # 检查是否是目录
        if not os.path.isdir(category_path):
            continue
            
        print(f"\n处理类别: {category}")
        
        # 递归删除所有隐藏文件和目录
        delete_hidden_files(category_path)
        
        # 遍历类别目录下的所有文件和文件夹
        for item in os.listdir(category_path):
            item_path = os.path.join(category_path, item)
            
            # 如果不是ground_truth或images，则删除
            if item not in ['ground_truth', 'images']:
                if os.path.isfile(item_path):
                    os.remove(item_path)
                    print(f"删除文件: {item_path}")
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
                    print(f"删除目录: {item_path}")
                continue
            
            # 如果是images目录，删除带有'good'的文件
            if item == 'images':
                images_dir = item_path
                for image_file in os.listdir(images_dir):
                    if 'good' in image_file.lower():
                        image_path = os.path.join(images_dir, image_file)
                        os.remove(image_path)
                        print(f"删除good图像: {image_path}")

def main():
    # MVTec数据集路径
    mvtec_dir = "dataset/Train/mvtec_anomaly_detection"
    
    # 检查目录是否存在
    if not os.path.exists(mvtec_dir):
        print(f"错误: 目录 {mvtec_dir} 不存在!")
        return
    
    print("开始清理MVTec数据集...")
    clean_mvtec_dataset(mvtec_dir)
    print("\n清理完成!")

if __name__ == "__main__":
    main() 