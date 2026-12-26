import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import hiera
import hieraAdapter
import dinov2Projection
from torch.utils.data import Dataset, DataLoader
import os
import argparse
VISA_DIR = os.environ.get('VISA_TRAIN_DIR', os.path.join('dataset', 'Train', 'VisA'))      # <object>/Data/Images/Anomaly, <object>/Data/Masks/Anomaly
VISA_DIR_TEST = os.environ.get('VISA_TEST_DIR', os.path.join('dataset', 'Test', 'VisA'))    # <object>/Data/Images/Normal
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import seaborn as sns
import random
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans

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
    T.Resize((224, 224), interpolation=T.InterpolationMode.NEAREST),
    # T.ToTensor()
    T.Lambda(lambda x: torch.from_numpy(np.array(x)).long())
])

class MemoryBankDataset(Dataset):
    def __init__(self, image_dir, transform, transform1):
        self.image_dir = image_dir
        self.transform = transform
        self.transform1 = transform1
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith(('.png', '.JPG'))])
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        img = Image.open(img_path).convert('RGB')
        return (
            self.transform(img),
            self.transform1(img),
            img_name
        )

class TestDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform, transform1, mask_transform):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.transform1 = transform1
        self.mask_transform = mask_transform
        self.images = []
        for f in os.listdir(image_dir):
            if f.lower().endswith('.jpg'):
                mask_name = os.path.splitext(f)[0] + '.png'
                if os.path.exists(os.path.join(mask_dir, mask_name)):
                    self.images.append(f)
        self.images = sorted(self.images)
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_name = os.path.splitext(img_name)[0] + '.png'
        mask_path = os.path.join(self.mask_dir, mask_name)
        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L').resize((224, 224), Image.NEAREST)
        mask_np = np.array(mask)
        mask_bin = (mask_np > 0).astype(np.uint8)
        mask_tensor = torch.from_numpy(mask_bin).long()
        return (
            self.transform(img),
            self.transform1(img),
            mask_tensor,
            img_name
        )

def sinkhorn_kmeans(features, n_clusters, epsilon=0.05, max_iter=100):
    """
    使用Sinkhorn K-means进行聚类
    
    Args:
        features: 特征向量 [N, D]
        n_clusters: 聚类数量
        epsilon: Sinkhorn正则化参数
        max_iter: 最大迭代次数
    
    Returns:
        prototypes: 聚类中心 [K, D]
    """
    # 初始化聚类中心
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    prototypes = torch.from_numpy(kmeans.fit(features.cpu().numpy()).cluster_centers_).to(features.device)
    
    for _ in range(max_iter):
        # 计算距离矩阵
        dist = torch.cdist(features, prototypes)
        
        # Sinkhorn迭代
        P = torch.softmax(-dist / epsilon, dim=1)
        P = P / P.sum(dim=0, keepdim=True)
        P = P / P.sum(dim=1, keepdim=True)
        
        # 更新聚类中心
        prototypes = torch.matmul(P.T, features) / P.sum(dim=0, keepdim=True).T
    
    return prototypes

def calculate_anomaly_score(features_list, prototypes_list, patch_size=4, fusion_method='average', threshold=0.5):
    """
    计算异常分数，使用多层特征，每层独立处理
    
    Args:
        features_list: 多层特征图列表，每个元素为 [H, W, D]
        prototypes_list: 多层原型向量列表，每个元素为 [K, D]
        patch_size: 块大小
        fusion_method: 融合方法 ('average', 'weighted', 'max', 'voting')
        threshold: 二值化阈值
    
    Returns:
        anomaly_map: 异常分数图 [H, W]
    """
    # 获取第一层的尺寸作为最终输出尺寸
    final_H, final_W = features_list[0].shape[:2]
    layer_anomaly_maps = []
    
    # 对每一层特征独立计算异常分数
    for features, prototypes in zip(features_list, prototypes_list):
        H, W = features.shape[:2]
        layer_anomaly_map = np.zeros((H, W))
        
        # 分块计算
        for i in range(0, H, patch_size):
            for j in range(0, W, patch_size):
                # 获取当前块
                h_end = min(i + patch_size, H)
                w_end = min(j + patch_size, W)
                patch = features[i:h_end, j:w_end]
                
                # 计算到所有原型的距离
                patch_flat = patch.reshape(-1, patch.shape[-1])
                dist = torch.cdist(patch_flat, prototypes)
                min_dist = torch.min(dist, dim=1)[0]
                
                # 填充异常图
                layer_anomaly_map[i:h_end, j:w_end] = min_dist.reshape(h_end-i, w_end-j).cpu().numpy()
        
        # 归一化当前层的异常图
        layer_anomaly_map = (layer_anomaly_map - layer_anomaly_map.min()) / (layer_anomaly_map.max() - layer_anomaly_map.min())
        
        # 将当前层的异常图上采样到最终尺寸
        layer_anomaly_map = F.interpolate(
            torch.from_numpy(layer_anomaly_map).unsqueeze(0).unsqueeze(0),
            size=(final_H, final_W),
            mode='bilinear',
            align_corners=False
        ).squeeze().numpy()
        
        layer_anomaly_maps.append(layer_anomaly_map)
    
    # 融合多层异常图
    if fusion_method == 'average':
        # 简单平均
        final_anomaly_map = np.mean(layer_anomaly_maps, axis=0)
    
    elif fusion_method == 'weighted':
        # 加权平均
        weights = [0.1, 0.2, 0.3, 0.4]  # 权重可以根据需要调整
        final_anomaly_map = np.average(layer_anomaly_maps, axis=0, weights=weights)
    
    elif fusion_method == 'max':
        # 取最大值
        final_anomaly_map = np.max(layer_anomaly_maps, axis=0)
    
    elif fusion_method == 'voting':
        # 投票（对二值化后的结果进行投票）
        binary_maps = [(map > threshold).astype(np.float32) for map in layer_anomaly_maps]
        final_anomaly_map = np.mean(binary_maps, axis=0)
    
    else:
        raise ValueError(f"Unknown fusion method: {fusion_method}")
    
    return final_anomaly_map

def calculate_metrics(pred, target, threshold=0.5):
    """
    计算评估指标
    
    Args:
        pred: 预测图 [H, W]
        target: 真实标签 [H, W]
        threshold: 二值化阈值
    """
    # 确保预测图和真实标签具有相同的尺寸
    if pred.shape != target.shape:
        pred = F.interpolate(
            torch.from_numpy(pred).unsqueeze(0).unsqueeze(0),
            size=target.shape,
            mode='bilinear',
            align_corners=False
        ).squeeze().numpy()
    
    # 将预测和标签转换为二值图像
    pred = (pred > threshold).astype(np.uint8)
    target = target.astype(np.uint8)
    
    # 计算混淆矩阵
    tn, fp, fn, tp = confusion_matrix(target.flatten(), pred.flatten()).ravel()
    
    # 计算各种指标
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # 计算IoU
    intersection = np.logical_and(target, pred).sum()
    union = np.logical_or(target, pred).sum()
    iou = intersection / union if union > 0 else 0
    
    # 计算Dice系数
    dice = (2 * intersection) / (target.sum() + pred.sum()) if (target.sum() + pred.sum()) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'iou': iou,
        'dice': dice
    }

def plot_confusion_matrix(y_true, y_pred, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()

def main():
    ap = argparse.ArgumentParser(description='NexViTAD on one target category: a memory bank of normal images, Sinkhorn K-means prototypes, '
                                     'anomaly maps and pixel-level metrics for four fusion methods.')
    ap.add_argument('--checkpoint', default='outputs/final_model.pth', help='trained adapters and DINOv2 projection (final_model.pth)')
    ap.add_argument('--test_images', default=os.path.join(VISA_DIR, 'candle', 'Data', 'Images', 'Anomaly'), help='anomalous images of the target object')
    ap.add_argument('--test_masks', default=os.path.join(VISA_DIR, 'candle', 'Data', 'Masks', 'Anomaly'), help='their masks (<image name>.png)')
    ap.add_argument('--memory_images', default=os.path.join(VISA_DIR_TEST, 'candle', 'Data', 'Images', 'Normal'), help='normal images of the target object')
    ap.add_argument('--output_dir', default='outputs/inference_results')
    ap.add_argument('--num_prototypes', type=int, default=30, help='prototypes per feature level')
    ap.add_argument('--memory_bank_size', type=int, default=10, help='normal images in the memory bank')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    random.seed(a.seed)
    # 配置参数
    num_prototypes, memory_bank_size = a.num_prototypes, a.memory_bank_size
    patch_size = 4  # 块大小
    threshold = 0.7  # 二值化阈值
    fusion_methods = ['average', 'weighted', 'max', 'voting']
    
    # 创建测试数据集
    test_dataset = TestDataset(
        image_dir=a.test_images,
        mask_dir=a.test_masks,
        transform=transform,
        transform1=transform1,
        mask_transform=mask_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    
    # 创建memory bank数据集
    memory_dataset = MemoryBankDataset(
        image_dir=a.memory_images,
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
    
    # 加载模型
    checkpoint = torch.load(a.checkpoint, map_location=device)
    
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
    
    # 提取memory bank特征
    print("Extracting memory bank features...")
    memory_features = [[] for _ in range(4)]  # 存储四层特征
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
                features = features[0].permute(1, 2, 0)  # [H, W, D]
                memory_features[i].append(features)
    
    # 对每一层特征进行聚类
    print("Performing Sinkhorn K-means clustering for each layer...")
    prototypes = []
    for layer_features in memory_features:
        # 将当前层的所有特征图展平
        flattened_features = torch.cat([f.reshape(-1, f.shape[-1]) for f in layer_features], dim=0)
        # 对当前层进行聚类
        layer_prototypes = sinkhorn_kmeans(flattened_features, num_prototypes)
        prototypes.append(layer_prototypes)
    
    # 创建输出目录
    output_dir = a.output_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'original'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'ground_truth'), exist_ok=True)
    
    # 为每种融合方法创建子目录
    for method in fusion_methods:
        os.makedirs(os.path.join(output_dir, f'anomaly_maps_{method}'), exist_ok=True)
    
    # 初始化评估指标
    all_metrics = {method: [] for method in fusion_methods}
    all_preds = {method: [] for method in fusion_methods}
    all_targets = []
    
    # 推理和评估
    print("Performing inference...")
    with torch.no_grad():
        for x, x_s, y, img_name in tqdm(test_loader, desc="Processing images"):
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
            # 获取所有层的特征
            features_list = [features[0].permute(1, 2, 0) for features in combined_features]  # [H, W, D]
            
            # 保存原始图像和真实标签（只保存一次）
            img = x[0].cpu().permute(1, 2, 0).numpy()
            img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
            img = np.clip(img, 0, 1)
            plt.imsave(
                os.path.join(output_dir, 'original', img_name[0]),
                img
            )
            
            # 获取真实标签并保存
            target = y[0].numpy()
            plt.imsave(
                os.path.join(output_dir, 'ground_truth', img_name[0]),
                target,
                cmap='gray'
            )
            
            # 对每种融合方法进行评估
            for method in fusion_methods:
                # 计算异常分数
                anomaly_map = calculate_anomaly_score(features_list, prototypes, patch_size, fusion_method=method, threshold=threshold)
                
                # 应用高斯滤波
                anomaly_map = gaussian_filter(anomaly_map, sigma=2)
                
                # 归一化到[0,1]范围
                anomaly_map = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min())
                
                # 将异常图上采样到与标签相同的大小
                anomaly_map_resized = F.interpolate(
                    torch.from_numpy(anomaly_map).unsqueeze(0).unsqueeze(0),
                    size=target.shape,
                    mode='bilinear',
                    align_corners=False
                ).squeeze().numpy()
                
                # 保存上采样后的异常图
                plt.imsave(
                    os.path.join(output_dir, f'anomaly_maps_{method}', img_name[0]),
                    anomaly_map_resized,
                    cmap='jet'
                )
                
                # 计算评估指标
                metrics = calculate_metrics(anomaly_map_resized, target, threshold)
                all_metrics[method].append(metrics)
                
                # 收集预测和标签用于混淆矩阵
                all_preds[method].extend((anomaly_map_resized > threshold).astype(np.uint8).flatten())
            
            all_targets.extend(target.flatten())
    
    # 计算并打印每种方法的平均指标
    print("\nEvaluation Results for Different Fusion Methods:")
    print("-" * 70)
    
    # 创建结果汇总文件
    with open(os.path.join(output_dir, 'summary.txt'), 'w') as f:
        f.write("Evaluation Results Summary\n")
        f.write("=" * 50 + "\n\n")
        
        for method in fusion_methods:
            # 计算平均指标
            avg_metrics = {
                metric: np.mean([m[metric] for m in all_metrics[method]])
                for metric in all_metrics[method][0].keys()
            }
            
            print(f"\n{method.upper()} Fusion:")
            print("-" * 50)
            f.write(f"\n{method.upper()} Fusion:\n")
            f.write("-" * 50 + "\n")
            
            for metric, value in avg_metrics.items():
                print(f"{metric}: {value:.4f}")
                f.write(f"{metric}: {value:.4f}\n")
            
            # 确保预测和标签的维度匹配
            preds = np.array(all_preds[method])
            targets = np.array(all_targets)
            
            # 绘制混淆矩阵
            plot_confusion_matrix(
                targets,
                preds,
                os.path.join(output_dir, f'confusion_matrix_{method}.png')
            )
            
            # 保存详细评估结果
            with open(os.path.join(output_dir, f'evaluation_results_{method}.txt'), 'w') as method_f:
                method_f.write(f"Evaluation Results for {method.upper()} Fusion:\n")
                method_f.write("-" * 50 + "\n")
                for metric, value in avg_metrics.items():
                    method_f.write(f"{metric}: {value:.4f}\n")

if __name__ == '__main__':
    main()
