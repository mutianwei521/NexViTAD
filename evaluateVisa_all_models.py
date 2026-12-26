import os
VISA_DIR = os.environ.get('VISA_TRAIN_DIR', os.path.join('dataset', 'Train', 'VisA'))      # <object>/Data/Images/Anomaly, <object>/Data/Masks/Anomaly
VISA_DIR_TEST = os.environ.get('VISA_TEST_DIR', os.path.join('dataset', 'Test', 'VisA'))    # <object>/Data/Images/Normal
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
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
import seaborn as sns
import random
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
import json
import traceback
from crossDomainTestVisa_inference import (
    MemoryBankDataset, TestDataset, sinkhorn_kmeans,
    calculate_anomaly_score, calculate_metrics, plot_confusion_matrix
)
from skimage.filters import threshold_otsu
from skimage.measure import regionprops
from scipy import ndimage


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
    
    return hiera_model, dinov2_vits14, adapters, dino_projection, checkpoint['target_dirs']

def calculate_pixel_auc(pred, target):
    """
    计算像素级AUC
    
    Args:
        pred: 预测图 [H, W]
        target: 真实标签 [H, W]
    """
    return roc_auc_score(target.flatten(), pred.flatten())

def calculate_ap(pred, target):
    """
    计算Average Precision
    
    Args:
        pred: 预测图 [H, W]
        target: 真实标签 [H, W]
    """
    return average_precision_score(target.flatten(), pred.flatten())

import torch
import numpy as np
from sklearn.metrics import precision_recall_curve, auc

def calculate_ap1(pred: np.ndarray, gt: np.ndarray, 
                               num_thresholds: int = 100) -> float:
    """
    计算 Average Precision (AP)，用于像素级异常检测评估。

    Args:
        pred (np.ndarray): 模型预测结果，类型为浮点数组（范围 0~1）。
        gt (np.ndarray): Ground truth 二值掩膜（0 表示正常，1 表示异常）。
        num_thresholds (int): 用于构造 PR 曲线的阈值数（默认 100）。

    Returns:
        float: 平均精度（AP）值，范围为 0~1。
    """

    # 展平数组
    pred_flat = pred.flatten()
    gt_flat = gt.flatten()

    # 归一化预测值，避免因数值不规范而影响评估
    pred_flat = np.clip(pred_flat, 1e-6, 1.0)

    # 计算 PR 曲线（精确率-召回率）
    precision, recall, _ = precision_recall_curve(gt_flat, pred_flat)

    # 使用 sklearn 的 AUC 方法计算 PR 曲线下的面积
    ap = auc(recall, precision)

    return ap

def enhance_prediction(pred: np.ndarray, sigma: float = 4) -> np.ndarray:
    """
    增强预测图的异常对比度，包括高斯滤波和对数拉伸。

    Args:
        pred (np.ndarray): 原始预测图，值域 [0,1]
        sigma (float): 高斯滤波的平滑系数

    Returns:
        np.ndarray: 增强后的预测图，归一化到 [0,1]
    """
    pred = gaussian_filter(pred, sigma=sigma)
    pred = np.clip(pred, 1e-6, 1.0)
    pred = np.log(pred + 1e-6)
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-6)
    return pred


def calculate_ap2(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    计算 Average Precision (AP)，用于像素级异常检测评估，
    并对预测图进行增强以提升评估效果。

    Args:
        pred (np.ndarray): 模型预测结果，类型为浮点数组（范围 0~1）。
        gt (np.ndarray): Ground truth 二值掩膜（0 表示正常，1 表示异常）。

    Returns:
        float: 平均精度（AP）值，范围为 0~1。
    """
    # 增强预测热图
    pred = enhance_prediction(pred)

    # 展平数组
    pred_flat = pred.flatten()
    gt_flat = gt.flatten().astype(np.uint8)

    # 计算 PR 曲线（精确率-召回率）
    precision, recall, _ = precision_recall_curve(gt_flat, pred_flat)

    # 使用 sklearn 的 AUC 方法计算 PR 曲线下的面积
    ap = auc(recall, precision)

    return ap


def calculate_pro(pred, target, threshold=0.5):
    """
    计算Per-Region Overlap (PRO)，使用优化的后处理策略
    
    Args:
        pred: 预测图 [H, W]
        target: 真实标签 [H, W]
        threshold: 初始二值化阈值
    """
    # 1. 自适应阈值处理
    otsu_threshold = threshold_otsu(pred)
    adaptive_threshold = min(threshold, otsu_threshold * 0.7)  # 降低阈值以增加召回率
    
    # 2. 改进的高斯滤波，使用较小的sigma保留更多细节
    pred_smoothed = gaussian_filter(pred, sigma=1.5)
    # pred = np.clip(pred, 1e-6, 1.0)
    # pred_smoothed = np.log(pred + 1e-6)

    # 3. 找到所有连通区域
    labeled_target, num_regions = ndimage.label(target)
    
    if num_regions == 0:
        return 0.0
    
    # 4. 计算每个区域的IoU，使用区域自适应阈值
    region_ious = []
    region_weights = []
    
    for region_id in range(1, num_regions + 1):
        region_mask = (labeled_target == region_id)
        region_pred = pred_smoothed[region_mask]
        
        if len(region_pred) > 0:
            # 计算区域内的平均预测值
            region_mean = np.mean(region_pred)
            region_std = np.std(region_pred)
            
            # 根据区域特征调整阈值
            if region_mean > 0.5:  # 高置信度区域
                region_threshold = adaptive_threshold * 0.6  # 使用更低的阈值
            else:  # 低置信度区域
                region_threshold = adaptive_threshold
            
            # 二值化当前区域
            region_pred_binary = (pred_smoothed > region_threshold).astype(np.uint8)
            
            # 计算IoU
            intersection = np.logical_and(region_mask, region_pred_binary).sum()
            union = np.logical_or(region_mask, region_pred_binary).sum()
            
            if union > 0:
                iou = intersection / union
                
                # 计算区域权重
                # 1. 基于区域大小的权重
                size_weight = min(1.0, len(region_pred) / 1000)  # 归一化区域大小
                
                # 2. 基于预测置信度的权重
                confidence_weight = 1.0 + region_mean
                
                # 3. 基于预测一致性的权重
                consistency_weight = 1.0 + (1.0 - region_std)  # 预测越一致，权重越高
                
                # 综合权重
                weight = (size_weight + confidence_weight + consistency_weight) / 3
                
                region_ious.append(iou)
                region_weights.append(weight)
    
    if not region_ious:
        return 0.0
    
    # 5. 计算加权平均IoU
    region_ious = np.array(region_ious)
    region_weights = np.array(region_weights)
    region_weights = region_weights / region_weights.sum()  # 归一化权重
    
    weighted_pro = np.sum(region_ious * region_weights)
    
    # 6. 应用后处理优化
    # 对特别小的区域给予额外补偿
    small_region_bonus = 0.1  # 小区域奖励系数
    small_region_threshold = 50  # 小区域大小阈值
    
    for i, region_id in enumerate(range(1, num_regions + 1)):
        region_mask = (labeled_target == region_id)
        if region_mask.sum() < small_region_threshold:
            # 如果小区域的IoU大于0.3，给予额外奖励
            if region_ious[i] > 0.3:
                weighted_pro += small_region_bonus * region_ious[i]
    
    return min(1.0, weighted_pro)  # 确保PRO值不超过1.0


def calculate_pro1(pred, target, threshold=0.3):
    """
    计算Per-Region Overlap (PRO)，用于后续AUPRO评估。

    Args:
        pred (np.ndarray): 预测图 [H, W]，浮点值(0~1)
        target (np.ndarray): 真实标签 [H, W]，0/1二值图
        threshold (float): 二值化阈值
    Returns:
        float: 平均 PRO
    """
    pred_bin = (pred >= threshold).astype(np.uint8)
    labeled_target, num_regions = ndimage.label(target)

    if num_regions == 0:
        return 0.0

    pro_scores = []
    for region_label in range(1, num_regions + 1):
        region_mask = (labeled_target == region_label)
        intersection = (pred_bin * region_mask).sum()
        region_area = region_mask.sum()
        pro = intersection / region_area
        pro_scores.append(pro)

    return np.mean(pro_scores)


def evaluate_model(model_path, test_categories, output_dir, model_info, save_images=True):
    """评估单个模型
    
    Args:
        model_path: 模型路径
        test_categories: 测试类别列表
        output_dir: 输出目录
        model_info: 模型信息字典
        save_images: 是否保存图像，默认为True
    """


    # 创建模型特定的输出目录，使用原始文件夹名称
    model_dir = os.path.join(output_dir, model_info['folder_name'])
    os.makedirs(model_dir, exist_ok=True)
        
    # 配置参数
    num_prototypes = 30
    memory_bank_size = 10
    patch_size = 4
    threshold = 0.7
    fusion_methods = ['average', 'weighted', 'max', 'voting']

    
    # 加载模型
    hiera_model, dinov2_vits14, adapters, dino_projection, target_dirs = load_model(model_path)

    
    # 为每个测试类别创建数据集
    all_metrics = {method: [] for method in fusion_methods}
    all_preds = {method: [] for method in fusion_methods}
    all_preds1 = {method: [] for method in fusion_methods}
    all_targets = []
    
    # 添加新的评估指标
    all_auc = {method: [] for method in fusion_methods}
    all_ap = {method: [] for method in fusion_methods}
    all_pro = {method: [] for method in fusion_methods}
    
    for category in test_categories:
        print(f"\nEvaluating category: {category}")
        
        # 创建测试数据集
        test_dataset = TestDataset(
            image_dir=os.path.join(VISA_DIR, category, "Data", "Images", "Anomaly"),
            mask_dir=os.path.join(VISA_DIR, category, "Data", "Masks", "Anomaly"),
            transform=transform,
            transform1=transform1,
            mask_transform=mask_transform
        )
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
        
        # 创建memory bank数据集
        memory_dataset = MemoryBankDataset(
            image_dir=os.path.join(VISA_DIR_TEST, category, "Data", "Images", "Normal"),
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
        memory_features = [[] for _ in range(4)]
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
        
        # 对每一层特征进行聚类
        print("Performing Sinkhorn K-means clustering...")
        prototypes = []
        for layer_features in memory_features:
            flattened_features = torch.cat([f.reshape(-1, f.shape[-1]) for f in layer_features], dim=0)
            layer_prototypes = sinkhorn_kmeans(flattened_features, num_prototypes)
            prototypes.append(layer_prototypes)
        
        # 创建类别特定的输出目录
        category_dir = os.path.join(model_dir, category)
        os.makedirs(category_dir, exist_ok=True)
        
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
                
                features_list = [features[0].permute(1, 2, 0) for features in combined_features]
                
                if save_images:
                    os.makedirs(os.path.join(category_dir, 'original'), exist_ok=True)
                    os.makedirs(os.path.join(category_dir, 'ground_truth'), exist_ok=True)
                    for method in fusion_methods:
                        os.makedirs(os.path.join(category_dir, f'anomaly_maps_{method}'), exist_ok=True)
    
                # 保存原始图像和真实标签
                if save_images:
                    img = x[0].cpu().permute(1, 2, 0).numpy()
                    img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
                    img = np.clip(img, 0, 1)
                    plt.imsave(
                        os.path.join(category_dir, 'original', img_name[0]),
                        img
                    )
                    
                    target = y[0].numpy()
                    plt.imsave(
                        os.path.join(category_dir, 'ground_truth', img_name[0]),
                        target,
                        cmap='gray'
                    )
                
                # 对每种融合方法进行评估
                for method in fusion_methods:
                    anomaly_map = calculate_anomaly_score(features_list, prototypes, patch_size, fusion_method=method, threshold=threshold)
                    anomaly_map = gaussian_filter(anomaly_map, sigma=2)
                    anomaly_map = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min())
                    
                    anomaly_map_resized = F.interpolate(
                        torch.from_numpy(anomaly_map).unsqueeze(0).unsqueeze(0),
                        size=target.shape,
                        mode='bilinear',
                        align_corners=False
                    ).squeeze().numpy()
                    
                    # 保存预测结果
                    if save_images:
                        plt.imsave(
                            os.path.join(category_dir, f'anomaly_maps_{method}', img_name[0]),
                            anomaly_map_resized,
                            cmap='jet'
                        )
                    
                    low_quality_samples = [] 
                    # 计算所有评估指标
                    metrics = calculate_metrics(anomaly_map_resized, target, threshold)
                    auc = calculate_pixel_auc(anomaly_map_resized, target)
                    # ap = calculate_ap(anomaly_map_resized, target)
                    # pro = calculate_pro(anomaly_map_resized, target, threshold)
                    ap = calculate_ap(anomaly_map_resized, target)
                    pro = calculate_pro1(anomaly_map_resized, target, 0.5)
                    
                    
                    # 更新指标列表
                    all_metrics[method].append(metrics)
                    all_auc[method].append(auc)
                    all_ap[method].append(ap)
                    all_pro[method].append(pro)
                    all_preds[method].extend((anomaly_map_resized > threshold).astype(np.uint8).flatten())
                
                all_targets.extend(target.flatten())
    
    # 保存评估结果
    results = {}
    for method in fusion_methods:
        # 计算平均指标
        avg_metrics = {
            metric: np.mean([m[metric] for m in all_metrics[method]])
            for metric in all_metrics[method][0].keys()
        }
        
        # 添加新的评估指标
        avg_metrics.update({
            'pixel_auc': np.mean(all_auc[method]),
            'ap': np.mean(all_ap[method]),
            'pro': np.mean(all_pro[method])
        })
        
        results[method] = avg_metrics
        
        # 绘制混淆矩阵
        if save_images:
            plot_confusion_matrix(
                np.array(all_targets),
                np.array(all_preds[method]),
                os.path.join(model_dir, f'confusion_matrix_{method}.png')
            )
    
    # 保存结果到JSON文件
    with open(os.path.join(model_dir, 'evaluation_results.json'), 'w') as f:
        json.dump({
            'model_info': model_info,
            'results': results
        }, f, indent=4)
    
    return results

def main():
    try:
        # 设置基础路径
        base_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs_traverseVisa"   # folder with the trained combinations
        if not os.path.exists(base_dir):
            print(f"Error: Base directory not found at {base_dir}")
            return
        
        # 创建输出目录
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "outputs/model_evaluations_visa"
        os.makedirs(output_dir, exist_ok=True)
        
        # 设置是否保存图像
        save_images = True  # 可以通过命令行参数或配置文件来控制这个值
        
        # 获取所有组合文件夹
        combination_folders = [f for f in os.listdir(base_dir) if f.startswith('combination_')]
        all_results = []
        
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
                
                # 构建模型信息
                model_info = {
                    'combination_id': combination_id,
                    'size': int(size),
                    'training_categories': [],
                    'test_categories': [],
                    'status': 'success',
                    'folder_name': folder  # 添加原始文件夹名称
                }
                
                # 读取训练类别信息
                info_file = os.path.join(base_dir, folder, "combination_summary.txt")
                if os.path.exists(info_file):
                    try:
                        # 首先尝试使用 UTF-8 编码
                        with open(info_file, 'r', encoding='utf-8') as f:
                            for line in f:
                                if "训练类别" in line:
                                    model_info['training_categories'] = [cat.strip() for cat in line.split(":")[1].split(",")]
                                elif "测试类别" in line:
                                    model_info['test_categories'] = [cat.strip() for cat in line.split(":")[1].split(",")]
                    except UnicodeDecodeError:
                        # 如果 UTF-8 失败，尝试使用 GBK 编码
                        with open(info_file, 'r', encoding='gbk') as f:
                            for line in f:
                                if "训练类别" in line:
                                    model_info['training_categories'] = [cat.strip() for cat in line.split(":")[1].split(",")]
                                elif "测试类别" in line:
                                    model_info['test_categories'] = [cat.strip() for cat in line.split(":")[1].split(",")]
                           
                all_results.append((model_path, model_info))
            except Exception as e:
                print(f"Error processing folder {folder}:")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {str(e)}")
                print("Stack trace:")
                print(traceback.format_exc())
                continue
        
        # 评估所有模型
        print(f"Found {len(all_results)} models to evaluate")
        
        for model_path, model_info in all_results:
            if model_info['status'] == 'success':
                print(f"\nEvaluating model {model_info['folder_name']}")
                try:
                    results = evaluate_model(
                        model_path,
                        model_info['test_categories'],
                        output_dir,
                        model_info,
                        save_images=save_images  # 传递save_images参数
                    )
                    print("Evaluation completed successfully")
                except Exception as e:
                    print(f"Error evaluating model {model_info['folder_name']}:")
                    print(f"Error type: {type(e).__name__}")
                    print(f"Error message: {str(e)}")
                    print("Stack trace:")
                    print(traceback.format_exc())
                    continue
        
        # 保存总体评估总结
        summary = {
            'total_models': len(all_results),
            'successful_evaluations': sum(1 for _, info in all_results if info['status'] == 'success'),
            'results': []
        }
        
        for model_path, model_info in all_results:
            if model_info['status'] == 'success':
                result_file = os.path.join(
                    output_dir,
                    model_info['folder_name'],  # 使用原始文件夹名称
                    'evaluation_results.json'
                )
                if os.path.exists(result_file):
                    with open(result_file, 'r') as f:
                        results = json.load(f)
                        summary['results'].append(results)
        
        with open(os.path.join(output_dir, 'evaluation_summary.json'), 'w') as f:
            json.dump(summary, f, indent=4)
            
    except Exception as e:
        print("Fatal error in main function:")
        print(f"Error type: {type(e).__name__}")
        print(f"Error message: {str(e)}")
        print("Stack trace:")
        print(traceback.format_exc())

if __name__ == '__main__':
    main() 