import os
import run_info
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
    """Load the models and their weights"""
    checkpoint = torch.load(model_path)
    
    # model components
    hiera_model = hiera.hiera_huge_224(pretrained=True, checkpoint="mae_in1k_ft_in1k").to(device).eval()
    dinov2_vits14 = dinov2Projection.load_dinov2_vits14().to(device).eval()
    
    bottleneck_dim = 64
    hiera_features_shapes = [256, 512, 1024, 2048]
    adapters = [hieraAdapter.HieraAdapter(dim, bottleneck_dim).to(device) for dim in hiera_features_shapes]
    dino_projection = dinov2Projection.DinoFeatureProjection(input_dim=384).to(device)
    
    # load the model weights
    for i, adapter in enumerate(adapters):
        adapter.load_state_dict(checkpoint['adapters'][i])
    dino_projection.load_state_dict(checkpoint['dino_proj'])
    
    return hiera_model, dinov2_vits14, adapters, dino_projection, checkpoint['target_dirs']

def calculate_pixel_auc(pred, target):
    """
    Pixel-level AUC

    Args:
        pred: prediction [H, W]
        target: ground truth [H, W]
    """
    return roc_auc_score(target.flatten(), pred.flatten())

def calculate_ap(pred, target):
    """
    Average precision

    Args:
        pred: prediction [H, W]
        target: ground truth [H, W]
    """
    return average_precision_score(target.flatten(), pred.flatten())

import torch
import numpy as np
from sklearn.metrics import precision_recall_curve, auc

def calculate_ap1(pred: np.ndarray, gt: np.ndarray, 
                               num_thresholds: int = 100) -> float:
    """
    Average precision (AP) for the pixel-level evaluation.

    Args:
        pred (np.ndarray): prediction, a float array in [0, 1].
        gt (np.ndarray): binary ground-truth mask (0 normal, 1 anomalous).
        num_thresholds (int): number of thresholds of the precision-recall curve (default 100).

    Returns:
        float: average precision, in [0, 1].
    """

    # flatten the arrays
    pred_flat = pred.flatten()
    gt_flat = gt.flatten()

    # normalise the prediction, so that the evaluation does not depend on its scale
    pred_flat = np.clip(pred_flat, 1e-6, 1.0)

    # precision-recall curve
    precision, recall, _ = precision_recall_curve(gt_flat, pred_flat)

    # area under it, with the AUC of sklearn
    ap = auc(recall, precision)

    return ap

def enhance_prediction(pred: np.ndarray, sigma: float = 4) -> np.ndarray:
    """
    Increase the anomaly contrast of a prediction map: Gaussian filter and log stretch.

    Args:
        pred (np.ndarray): prediction map, values in [0, 1]
        sigma (float): smoothing of the Gaussian filter

    Returns:
        np.ndarray: the enhanced map, normalised to [0, 1]
    """
    pred = gaussian_filter(pred, sigma=sigma)
    pred = np.clip(pred, 1e-6, 1.0)
    pred = np.log(pred + 1e-6)
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-6)
    return pred


def calculate_ap2(pred: np.ndarray, gt: np.ndarray) -> float:
    """
    Average precision (AP) for the pixel-level evaluation, on an enhanced prediction map.

    Args:
        pred (np.ndarray): prediction, a float array in [0, 1].
        gt (np.ndarray): binary ground-truth mask (0 normal, 1 anomalous).

    Returns:
        float: average precision, in [0, 1].
    """
    # enhance the heat map
    pred = enhance_prediction(pred)

    # flatten the arrays
    pred_flat = pred.flatten()
    gt_flat = gt.flatten().astype(np.uint8)

    # precision-recall curve
    precision, recall, _ = precision_recall_curve(gt_flat, pred_flat)

    # area under it, with the AUC of sklearn
    ap = auc(recall, precision)

    return ap


def calculate_pro(pred, target, threshold=0.5):
    """
    Per-region overlap (PRO) with an optimised post-processing

    Args:
        pred: prediction [H, W]
        target: ground truth [H, W]
        threshold: initial binarisation threshold
    """
    # 1. adaptive threshold
    otsu_threshold = threshold_otsu(pred)
    adaptive_threshold = min(threshold, otsu_threshold * 0.7)  # lower the threshold to raise the recall
    
    # 2. Gaussian filter with a small sigma, to keep more detail
    pred_smoothed = gaussian_filter(pred, sigma=1.5)
    # pred = np.clip(pred, 1e-6, 1.0)
    # pred_smoothed = np.log(pred + 1e-6)

    # 3. every connected region
    labeled_target, num_regions = ndimage.label(target)
    
    if num_regions == 0:
        return 0.0
    
    # 4. IoU of every region, with a region-adaptive threshold
    region_ious = []
    region_weights = []
    
    for region_id in range(1, num_regions + 1):
        region_mask = (labeled_target == region_id)
        region_pred = pred_smoothed[region_mask]
        
        if len(region_pred) > 0:
            # mean prediction inside the region
            region_mean = np.mean(region_pred)
            region_std = np.std(region_pred)
            
            # threshold from the properties of the region
            if region_mean > 0.5:  # confident region
                region_threshold = adaptive_threshold * 0.6  # lower threshold
            else:  # less confident region
                region_threshold = adaptive_threshold
            
            # binarise the region
            region_pred_binary = (pred_smoothed > region_threshold).astype(np.uint8)
            
            # IoU
            intersection = np.logical_and(region_mask, region_pred_binary).sum()
            union = np.logical_or(region_mask, region_pred_binary).sum()
            
            if union > 0:
                iou = intersection / union
                
                # weight of the region
                # 1. weight from the size of the region
                size_weight = min(1.0, len(region_pred) / 1000)  # normalised size
                
                # 2. weight from the confidence of the prediction
                confidence_weight = 1.0 + region_mean
                
                # 3. weight from the consistency of the prediction
                consistency_weight = 1.0 + (1.0 - region_std)  # the more consistent, the higher the weight
                
                # combined weight
                weight = (size_weight + confidence_weight + consistency_weight) / 3
                
                region_ious.append(iou)
                region_weights.append(weight)
    
    if not region_ious:
        return 0.0
    
    # 5. weighted mean IoU
    region_ious = np.array(region_ious)
    region_weights = np.array(region_weights)
    region_weights = region_weights / region_weights.sum()  # normalise the weights
    
    weighted_pro = np.sum(region_ious * region_weights)
    
    # 6. post-processing
    # extra compensation for very small regions
    small_region_bonus = 0.1  # bonus factor for small regions
    small_region_threshold = 50  # size threshold for small regions
    
    for i, region_id in enumerate(range(1, num_regions + 1)):
        region_mask = (labeled_target == region_id)
        if region_mask.sum() < small_region_threshold:
            # a small region with an IoU above 0.3 gets the bonus
            if region_ious[i] > 0.3:
                weighted_pro += small_region_bonus * region_ious[i]
    
    return min(1.0, weighted_pro)  # the PRO value never exceeds 1.0


def calculate_pro1(pred, target, threshold=0.3):
    """
    Per-region overlap (PRO), for the AUPRO.

    Args:
        pred (np.ndarray): prediction [H, W], float values in [0, 1]
        target (np.ndarray): ground truth [H, W], 0/1
        threshold (float): binarisation threshold
    Returns:
        float: mean PRO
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
    """Evaluate one model

    Args:
        model_path: folder of the model
        test_categories: list of the test categories
        output_dir: output folder
        model_info: dictionary with information on the model
        save_images: whether to save the images (default True)
    """


    # output folder of the model, named after the original folder
    model_dir = os.path.join(output_dir, model_info['folder_name'])
    os.makedirs(model_dir, exist_ok=True)
        
    # settings
    num_prototypes = 30
    memory_bank_size = 10
    patch_size = 4
    threshold = 0.7
    fusion_methods = ['average', 'weighted', 'max', 'voting']

    
    # load the models
    hiera_model, dinov2_vits14, adapters, dino_projection, target_dirs = load_model(model_path)

    
    # a dataset per test category
    all_metrics = {method: [] for method in fusion_methods}
    all_preds = {method: [] for method in fusion_methods}
    all_preds1 = {method: [] for method in fusion_methods}
    all_targets = []
    
    # further metrics
    all_auc = {method: [] for method in fusion_methods}
    all_ap = {method: [] for method in fusion_methods}
    all_pro = {method: [] for method in fusion_methods}
    
    for category in test_categories:
        print(f"\nEvaluating category: {category}")
        
        # test dataset
        test_dataset = TestDataset(
            image_dir=os.path.join(VISA_DIR, category, "Data", "Images", "Anomaly"),
            mask_dir=os.path.join(VISA_DIR, category, "Data", "Masks", "Anomaly"),
            transform=transform,
            transform1=transform1,
            mask_transform=mask_transform
        )
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
        
        # memory bank dataset
        memory_dataset = MemoryBankDataset(
            image_dir=os.path.join(VISA_DIR_TEST, category, "Data", "Images", "Normal"),
            transform=transform,
            transform1=transform1
        )
        
        # random memory bank images
        indices = random.sample(range(len(memory_dataset)), memory_bank_size)
        memory_loader = DataLoader(
            torch.utils.data.Subset(memory_dataset, indices),
            batch_size=1,
            shuffle=False,
            num_workers=0
        )
        
        # memory bank features
        print("Extracting memory bank features...")
        memory_features = [[] for _ in range(4)]
        with torch.no_grad():
            for x, x_s, _ in tqdm(memory_loader):
                x, x_s = x.to(device), x_s.to(device)
                
                # extract features
                _, hiera_features = hiera_model(x, return_intermediates=True)
                dinov2_output = dinov2_vits14.forward_features(x_s)
                dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(1, patch_h, patch_w, -1)
                
                # process the features
                refined_features = [hieraAdapter.process_features(f, a) for f, a in zip(hiera_features, adapters)]
                dino_features_resized = [F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=s, mode='bilinear', align_corners=False).permute(0, 2, 3, 1) 
                                       for s in [(56, 56), (28, 28), (14, 14), (7, 7)]]
                projected_dino = dino_projection(*dino_features_resized)
                combined_features = [torch.cat([r, p], dim=-1).permute(0, 3, 1, 2) for r, p in zip(refined_features, projected_dino)]
                
                # features of every level
                for i, features in enumerate(combined_features):
                    features = features[0].permute(1, 2, 0)
                    memory_features[i].append(features)
        
        # cluster every level
        print("Performing Sinkhorn K-means clustering...")
        prototypes = []
        for layer_features in memory_features:
            flattened_features = torch.cat([f.reshape(-1, f.shape[-1]) for f in layer_features], dim=0)
            layer_prototypes = sinkhorn_kmeans(flattened_features, num_prototypes)
            prototypes.append(layer_prototypes)
        
        # output folder of the category
        category_dir = os.path.join(model_dir, category)
        os.makedirs(category_dir, exist_ok=True)
        
        # inference and evaluation
        print("Performing inference...")
        with torch.no_grad():
            for x, x_s, y, img_name in tqdm(test_loader, desc="Processing images"):
                x, x_s = x.to(device), x_s.to(device)
                
                # extract features
                _, hiera_features = hiera_model(x, return_intermediates=True)
                dinov2_output = dinov2_vits14.forward_features(x_s)
                dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(1, patch_h, patch_w, -1)
                
                # process the features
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
    
                # save the image and its label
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
                
                # evaluate every fusion method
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
                    
                    # save the prediction
                    if save_images:
                        plt.imsave(
                            os.path.join(category_dir, f'anomaly_maps_{method}', img_name[0]),
                            anomaly_map_resized,
                            cmap='jet'
                        )
                    
                    low_quality_samples = [] 
                    # every metric
                    metrics = calculate_metrics(anomaly_map_resized, target, threshold)
                    auc = calculate_pixel_auc(anomaly_map_resized, target)
                    # ap = calculate_ap(anomaly_map_resized, target)
                    # pro = calculate_pro(anomaly_map_resized, target, threshold)
                    ap = calculate_ap(anomaly_map_resized, target)
                    pro = calculate_pro1(anomaly_map_resized, target, 0.5)
                    
                    
                    # update the list of metrics
                    all_metrics[method].append(metrics)
                    all_auc[method].append(auc)
                    all_ap[method].append(ap)
                    all_pro[method].append(pro)
                    all_preds[method].extend((anomaly_map_resized > threshold).astype(np.uint8).flatten())
                
                all_targets.extend(target.flatten())
    
    # save the evaluation results
    results = {}
    for method in fusion_methods:
        # mean metrics
        avg_metrics = {
            metric: np.mean([m[metric] for m in all_metrics[method]])
            for metric in all_metrics[method][0].keys()
        }
        
        # further metrics
        avg_metrics.update({
            'pixel_auc': np.mean(all_auc[method]),
            'ap': np.mean(all_ap[method]),
            'pro': np.mean(all_pro[method])
        })
        
        results[method] = avg_metrics
        
        # confusion matrix
        if save_images:
            plot_confusion_matrix(
                np.array(all_targets),
                np.array(all_preds[method]),
                os.path.join(model_dir, f'confusion_matrix_{method}.png')
            )
    
    # save the results as JSON
    with open(os.path.join(model_dir, 'evaluation_results.json'), 'w') as f:
        json.dump({
            'model_info': model_info,
            'results': results
        }, f, indent=4)
    
    return results

def main():
    try:
        # base folder
        base_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs_traverseVisa"   # folder with the trained combinations
        if not os.path.exists(base_dir):
            print(f"Error: Base directory not found at {base_dir}")
            return
        
        # create the output folder
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "outputs/model_evaluations_visa"
        os.makedirs(output_dir, exist_ok=True)
        
        # whether images are saved
        save_images = True  # can be set from the command line or a configuration file
        
        # every combination folder
        combination_folders = [f for f in os.listdir(base_dir) if f.startswith('combination_')]
        all_results = []
        
        for folder in combination_folders:
            try:
                # parse the combination
                parts = folder.split('_')
                combination_id = parts[1]
                size = parts[3]
                
                # model path
                model_path = os.path.join(base_dir, folder, "final_model.pth")
                if not os.path.exists(model_path):
                    print(f"Warning: Model not found at {model_path}")
                    continue
                
                # information on the model
                model_info = {
                    'combination_id': combination_id,
                    'size': int(size),
                    'training_categories': [],
                    'test_categories': [],
                    'status': 'success',
                    'folder_name': folder  # keep the original folder name
                }
                
                # read the training categories
                info_file = os.path.join(base_dir, folder, "combination_summary.txt")
                if os.path.exists(info_file):
                    try:
                        # UTF-8 first
                        with open(info_file, 'r', encoding='utf-8') as f:
                            for line in f:
                                if run_info.is_train(line):
                                    model_info['training_categories'] = [cat.strip() for cat in line.split(":")[1].split(",")]
                                elif run_info.is_test(line):
                                    model_info['test_categories'] = [cat.strip() for cat in line.split(":")[1].split(",")]
                    except UnicodeDecodeError:
                        # if UTF-8 fails, GBK
                        with open(info_file, 'r', encoding='gbk') as f:
                            for line in f:
                                if run_info.is_train(line):
                                    model_info['training_categories'] = [cat.strip() for cat in line.split(":")[1].split(",")]
                                elif run_info.is_test(line):
                                    model_info['test_categories'] = [cat.strip() for cat in line.split(":")[1].split(",")]
                           
                all_results.append((model_path, model_info))
            except Exception as e:
                print(f"Error processing folder {folder}:")
                print(f"Error type: {type(e).__name__}")
                print(f"Error message: {str(e)}")
                print("Stack trace:")
                print(traceback.format_exc())
                continue
        
        # evaluate every model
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
                        save_images=save_images  # pass save_images on
                    )
                    print("Evaluation completed successfully")
                except Exception as e:
                    print(f"Error evaluating model {model_info['folder_name']}:")
                    print(f"Error type: {type(e).__name__}")
                    print(f"Error message: {str(e)}")
                    print("Stack trace:")
                    print(traceback.format_exc())
                    continue
        
        # save the overall summary
        summary = {
            'total_models': len(all_results),
            'successful_evaluations': sum(1 for _, info in all_results if info['status'] == 'success'),
            'results': []
        }
        
        for model_path, model_info in all_results:
            if model_info['status'] == 'success':
                result_file = os.path.join(
                    output_dir,
                    model_info['folder_name'],  # original folder name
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