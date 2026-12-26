import os
import sys
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import hiera
import hieraAdapter
import dinov2Projection
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import random
from crossDomainTest4_inference import (
    MemoryBankDataset, sinkhorn_kmeans
)
import umap
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import traceback

# Configure patch size
patch_h = 16
patch_w = 16

# Set device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Define image transforms
transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
transform1 = T.Compose([
    T.GaussianBlur(9, sigma=(0.1, 2.0)),
    T.Resize((patch_h * 14, patch_w * 14)),
    T.CenterCrop((patch_h * 14, patch_w * 14)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
mask_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor()
])

def load_model(model_path):
    """加载模型及其参数"""
    checkpoint = torch.load(model_path)
    
    # 初始化模型组件
    hiera_model = hiera.hiera_huge_224(pretrained=True, checkpoint="mae_in1k_ft_in1k").to(device).eval()
    dinov2_vits14 = dinov2Projection.load_dinov2_vits14().to(device).eval()
    
    bottleneck_dim = 64
    hiera_features_shapes = [256, 512, 1024, 2048]
    adapters = [hieraAdapter.HieraAdapter(dim, bottleneck_dim).to(device) for dim in hiera_features_shapes]
    dino_projection = dinov2Projection.DinoFeatureProjection(input_dim=384).to(device)
    
    # 加载模型参数
    for i, adapter in enumerate(adapters):
        adapter.load_state_dict(checkpoint['adapters'][i])
    dino_projection.load_state_dict(checkpoint['dino_proj'])
    
    return hiera_model, dinov2_vits14, adapters, dino_projection

def extract_features(model_path, category, memory_bank_size=100):
    """提取特征并进行聚类
    
    Args:
        model_path: 模型路径
        category: 类别名称
        memory_bank_size: memory bank大小
    """
    # 加载模型
    hiera_model, dinov2_vits14, adapters, dino_projection = load_model(model_path)
    
    # 创建memory bank数据集
    memory_dataset = MemoryBankDataset(
        image_dir=os.path.join("dataset/Test/mvtec_anomaly_detection", category, "images"),
        transform=transform,
        transform1=transform1
    )
    
    # 随机选择memory bank图像
    indices = random.sample(range(len(memory_dataset)), memory_bank_size)
    memory_loader = DataLoader(
        torch.utils.data.Subset(memory_dataset, indices),
        batch_size=1,
        shuffle=False,
        num_workers=0
    )
    
    # 提取memory bank特征
    print("Extracting memory bank features...")
    memory_features = [[] for _ in range(4)]  # 4个层的特征
    with torch.no_grad():
        for x, x_s, _ in tqdm(memory_loader):
            x, x_s = x.to(device), x_s.to(device)
            
            # 提取特征
            _, hiera_features = hiera_model(x, return_intermediates=True)
            dinov2_output = dinov2_vits14.forward_features(x_s)
            dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(1, patch_h, patch_w, -1)
            
            # 处理特征
            refined_features = [hieraAdapter.process_features(f, a) for f, a in zip(hiera_features, adapters)]
            dino_features_resized = [F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=s, mode='bilinear', align_corners=False).permute(0, 2, 3, 1) 
                                   for s in [(56, 56), (28, 28), (14, 14), (7, 7)]]
            projected_dino = dino_projection(*dino_features_resized)
            combined_features = [torch.cat([r, p], dim=-1).permute(0, 3, 1, 2) for r, p in zip(refined_features, projected_dino)]
            
            # 保存所有层的特征
            for i, features in enumerate(combined_features):
                features = features[0].permute(1, 2, 0)
                memory_features[i].append(features)
    
    return memory_features

class TestDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform, transform1, mask_transform):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.transform1 = transform1
        self.mask_transform = mask_transform
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith('.png')])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # 解析标签路径
        parts = img_name.replace('.png', '').split('-')
        defect_type = parts[2]  # e.g., 'crack'
        defect_id = parts[3]    # e.g., '000'

        mask_subdir = os.path.join(self.mask_dir, defect_type)
        mask_name = f"{defect_id}_mask.png"
        mask_path = os.path.join(mask_subdir, mask_name)

        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')  # 单通道
        
        return (
            self.transform(img),
            self.transform1(img),
            self.mask_transform(mask).squeeze(0).long(),
            img_name
        )

def extract_test_features(model_path, category):
    """提取测试集特征
    
    Args:
        model_path: 模型路径
        category: 类别名称
    """
    # 加载模型
    hiera_model, dinov2_vits14, adapters, dino_projection = load_model(model_path)
    
    # 创建测试数据集
    test_image_dir = os.path.join("dataset/Train/mvtec_anomaly_detection", category, "images")
    test_mask_dir = os.path.join("dataset/Train/mvtec_anomaly_detection", category, "ground_truth")
    
    # 检查路径是否存在
    if not os.path.exists(test_image_dir):
        raise ValueError(f"Test image directory not found: {test_image_dir}")
    if not os.path.exists(test_mask_dir):
        raise ValueError(f"Test mask directory not found: {test_mask_dir}")
    
    print(f"Loading test data from:")
    print(f"  Image directory: {test_image_dir}")
    print(f"  Mask directory: {test_mask_dir}")
    
    test_dataset = TestDataset(
        image_dir=test_image_dir,
        mask_dir=test_mask_dir,
        transform=transform,
        transform1=transform1,
        mask_transform=mask_transform
    )
    
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    
    # 提取特征
    print("Extracting test features...")
    test_features = [[] for _ in range(4)]  # 4个层的特征
    test_labels = []  # 存储标签
    test_names = []   # 存储图像名称
    
    with torch.no_grad():
        for x, x_s, label, img_name in tqdm(test_loader):
            x, x_s = x.to(device), x_s.to(device)
            
            # 提取特征
            _, hiera_features = hiera_model(x, return_intermediates=True)
            dinov2_output = dinov2_vits14.forward_features(x_s)
            dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(1, patch_h, patch_w, -1)
            
            # 处理特征
            refined_features = [hieraAdapter.process_features(f, a) for f, a in zip(hiera_features, adapters)]
            dino_features_resized = [F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=s, mode='bilinear', align_corners=False).permute(0, 2, 3, 1) 
                                   for s in [(56, 56), (28, 28), (14, 14), (7, 7)]]
            projected_dino = dino_projection(*dino_features_resized)
            combined_features = [torch.cat([r, p], dim=-1).permute(0, 3, 1, 2) for r, p in zip(refined_features, projected_dino)]
            
            # 保存所有层的特征
            for i, features in enumerate(combined_features):
                features = features[0].permute(1, 2, 0)
                test_features[i].append(features)
            
            test_labels.append(label[0])
            test_names.append(img_name[0])
    
    # 检查是否成功提取了特征
    for i, features in enumerate(test_features):
        if len(features) == 0:
            raise ValueError(f"No features extracted for layer {i+1}")
        print(f"Layer {i+1}: {len(features)} feature maps")
    
    return test_features, test_labels, test_names

def visualize_clusters(memory_features, test_features, test_labels, test_names, num_prototypes=10, 
                      layer_sample_ratios=None, output_dir="cluster_visualizations"):
    """可视化聚类结果
    
    Args:
        memory_features: 特征列表，每个元素是一个层的特征
        test_features: 测试集特征列表
        test_labels: 测试集mask列表，每个mask是[H, W]大小的张量
        test_names: 测试集图像名称列表
        num_prototypes: 聚类中心数量
        layer_sample_ratios: 每层的采样比例列表
        output_dir: 输出目录
    """
    if layer_sample_ratios is None:
        # 默认每层的采样比例
        layer_sample_ratios = [
            [0.1],  # layer 1
            [0.3],  # layer 2
            [0.5],  # layer 3
            [0.7]   # layer 4
        ]
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 对每一层特征进行聚类和可视化
    for layer_idx, (layer_memory_features, layer_test_features) in enumerate(zip(memory_features, test_features)):
        print(f"\nProcessing layer {layer_idx + 1}")
        
        # 获取当前层的采样比例
        current_layer_ratios = layer_sample_ratios[layer_idx]
        
        # 展平memory bank特征并进行聚类
        flattened_memory_features = torch.cat([f.reshape(-1, f.shape[-1]) for f in layer_memory_features], dim=0)
        print("Performing Sinkhorn K-means clustering on memory bank...")
        prototypes = sinkhorn_kmeans(flattened_memory_features, num_prototypes)
        
        # 标准化特征
        scaler = StandardScaler()
        scaler.fit(flattened_memory_features.cpu().numpy())
        memory_features_scaled = scaler.transform(flattened_memory_features.cpu().numpy())
        prototypes_scaled = scaler.transform(prototypes.cpu().numpy())
        
        # 使用UMAP进行降维
        print("Performing UMAP dimensionality reduction...")
        reducer = umap.UMAP(n_components=2, random_state=42)
        # 使用memory bank特征拟合UMAP
        memory_embedding = reducer.fit_transform(memory_features_scaled)
        prototypes_embedding = reducer.transform(prototypes_scaled)
        
        # 对每张测试图片单独处理
        for img_idx, (test_feature, mask, img_name) in enumerate(zip(layer_test_features, test_labels, test_names)):
            print(f"\nProcessing image: {img_name}")
            
            # 将特征图上采样到与mask相同的尺寸
            h, w = mask.shape
            # 将特征图从(H,W,C)转换为(C,H,W)格式用于上采样
            test_feature = test_feature.permute(2, 0, 1).unsqueeze(0)  # 添加batch维度
            test_feature_upsampled = F.interpolate(
                test_feature,
                size=(h, w),
                mode='bilinear',
                align_corners=False
            ).squeeze(0).permute(1, 2, 0)  # 转回(H,W,C)格式
            
            # 展平上采样后的特征
            flattened_test_feature = test_feature_upsampled.reshape(-1, test_feature_upsampled.shape[-1])
            test_features_scaled = scaler.transform(flattened_test_feature.cpu().numpy())
            test_embedding = reducer.transform(test_features_scaled)
            
            # 对当前层的每个采样比例进行可视化
            for ratio in current_layer_ratios:
                print(f"Visualizing layer {layer_idx + 1} with sampling ratio {ratio}")
                
                # 收集当前图片的正常和异常点的索引
                normal_indices = []
                abnormal_indices = []
                
                for i in range(h * w):
                    if i >= len(test_embedding):  # 跳过超出特征数量的点
                        continue
                    
                    # 计算特征点在原始图像中的位置
                    point_h = i // w
                    point_w = i % w
                    
                    # 根据mask值分类点的索引
                    if mask[point_h, point_w] == 0:
                        normal_indices.append(i)
                    else:
                        abnormal_indices.append(i)
                
                print(f"Image {img_name} - Normal points: {len(normal_indices)}, Abnormal points: {len(abnormal_indices)}")
                
                # 计算每种类型要采样的点数（保持1:1比例）
                num_samples_per_type = min(
                    int(len(normal_indices) * ratio),
                    len(abnormal_indices)
                )
                print(f"Sampling {num_samples_per_type} points for each type")
                
                # 随机采样正常和异常点
                sampled_normal_indices = random.sample(normal_indices, num_samples_per_type)
                sampled_abnormal_indices = random.sample(abnormal_indices, num_samples_per_type)
                
                # 合并采样后的点
                sampled_indices = sorted(sampled_normal_indices + sampled_abnormal_indices)
                sampled_test_embedding = test_embedding[sampled_indices]
                
                # 创建可视化图
                plt.figure(figsize=(15, 12))
                
                # 绘制正常点
                normal_points = sampled_test_embedding[:num_samples_per_type]
                plt.scatter(
                    normal_points[:, 0],
                    normal_points[:, 1],
                    c='blue',
                    alpha=0.3,
                    s=5,
                    label='Normal'
                )
                
                # 绘制异常点
                abnormal_points = sampled_test_embedding[num_samples_per_type:]
                plt.scatter(
                    abnormal_points[:, 0],
                    abnormal_points[:, 1],
                    c='red',
                    alpha=0.3,
                    s=5,
                    label='Abnormal'
                )
                
                # 绘制聚类中心
                plt.scatter(
                    prototypes_embedding[:, 0],
                    prototypes_embedding[:, 1],
                    c='black',
                    marker='*',
                    s=200,
                    label='Cluster centers'
                )
                
                # 添加聚类中心坐标标签
                for i, (x, y) in enumerate(prototypes_embedding):
                    plt.annotate(f'C{i+1}', (x, y), xytext=(5, 5), textcoords='offset points')
                
                # 添加图例和标题
                plt.title(f'Layer {layer_idx + 1} Clustering Visualization (UMAP)\nImage: {img_name}\nSampling Ratio: {ratio}\nNormal/Abnormal: {num_samples_per_type}/{num_samples_per_type}')
                plt.xlabel('UMAP 1')
                plt.ylabel('UMAP 2')
                plt.legend()
                
                # 创建图片特定的输出目录
                img_output_dir = os.path.join(output_dir, img_name.replace('.png', ''))
                os.makedirs(img_output_dir, exist_ok=True)
                
                # 保存图像
                plt.savefig(os.path.join(img_output_dir, f'layer_{layer_idx + 1}_clustering_ratio_{ratio}.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()
                
                # 创建热力图显示聚类中心之间的距离
                plt.figure(figsize=(10, 8))
                distance_matrix = np.zeros((num_prototypes, num_prototypes))
                for i in range(num_prototypes):
                    for j in range(num_prototypes):
                        distance_matrix[i, j] = np.linalg.norm(prototypes_scaled[i] - prototypes_scaled[j])
                
                sns.heatmap(distance_matrix, cmap='viridis', annot=True, fmt='.2f')
                plt.title(f'Layer {layer_idx + 1} Cluster Centers Distance Matrix\nImage: {img_name}\nSampling Ratio: {ratio}')
                plt.xlabel('Cluster ID')
                plt.ylabel('Cluster ID')
                plt.savefig(os.path.join(img_output_dir, f'layer_{layer_idx + 1}_distance_matrix_ratio_{ratio}.png'), 
                           dpi=300, bbox_inches='tight')
                plt.close()

def main():
    try:
        # 设置基础路径
        base_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs_traverse2/mvtec_combinations"   # folder with the trained combinations
        if not os.path.exists(base_dir):
            print(f"Error: Base directory not found at {base_dir}")
            return
        
        # 创建输出目录
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "outputs/cluster_visualizations2"
        os.makedirs(output_dir, exist_ok=True)
        
        # 获取所有组合文件夹
        combination_folders = [f for f in os.listdir(base_dir) if f.startswith('combination_')]
        
        for folder in combination_folders:
            try:
                # 解析组合信息
                parts = folder.split('_')
                combination_id = parts[1]
                size = parts[3]
                
                # 构建模型路径
                model_path = os.path.join(base_dir, folder, "final_model.pth")
                if not os.path.exists(model_path):
                    print(f"Warning: Model not found at {model_path}")
                    continue
                
                # 读取训练类别信息
                info_file = os.path.join(base_dir, folder, "combination_summary.txt")
                if not os.path.exists(info_file):
                    print(f"Warning: Summary file not found at {info_file}")
                    continue
                
                # 读取训练和测试类别
                training_categories = []
                test_categories = []
                with open(info_file, 'r', encoding='utf-8') as f:
                    for line in f:
                        if line.startswith("训练类别:"):
                            training_categories = [cat.strip() for cat in line.split(":")[1].split(",")]
                        elif line.startswith("测试类别:"):
                            test_categories = [cat.strip() for cat in line.split(":")[1].split(",")]
                
                print(f"\nProcessing model: {folder}")
                print(f"Training categories: {training_categories}")
                print(f"Test categories: {test_categories}")
                
                # 为每个测试类别创建可视化
                for category in test_categories:
                    try:
                        print(f"\nVisualizing category: {category}")
                        
                        # 创建类别特定的输出目录
                        category_output_dir = os.path.join(output_dir, folder, category)
                        
                        # 设置参数
                        num_prototypes = 10
                        memory_bank_size = 30
                        
                        # 设置每层的采样比例
                        layer_sample_ratios = [
                            [0.1],  # layer 1
                            [0.3],  # layer 2
                            [0.5],  # layer 3
                            [0.7]   # layer 4
                        ]
                        
                        # 提取memory bank特征
                        memory_features = extract_features(model_path, category, memory_bank_size)
                        
                        # 提取测试集特征
                        test_features, test_labels, test_names = extract_test_features(model_path, category)
                        
                        # 可视化聚类结果
                        visualize_clusters(
                            memory_features,
                            test_features,
                            test_labels,
                            test_names,
                            num_prototypes,
                            layer_sample_ratios,
                            category_output_dir
                        )
                        
                        print(f"Visualization completed for {category}")
                        
                    except Exception as e:
                        print(f"Error processing category {category}:")
                        print(f"Error type: {type(e).__name__}")
                        print(f"Error message: {str(e)}")
                        print("Stack trace:")
                        print(traceback.format_exc())
                        continue
                
            except Exception as e:
                print(f"Error processing folder {folder}:")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {str(e)}")
                print("Stack trace:")
                print(traceback.format_exc())
                continue
        
        print("\nAll visualizations completed!")
        
    except Exception as e:
        print("Fatal error in main function:")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        print("Stack trace:")
        print(traceback.format_exc())

if __name__ == '__main__':
    main() 