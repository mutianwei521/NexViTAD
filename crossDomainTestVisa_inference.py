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
    Sinkhorn K-means clustering

    Args:
        features: feature vectors [N, D]
        n_clusters: number of clusters
        epsilon: Sinkhorn regularisation
        max_iter: maximum number of iterations

    Returns:
        prototypes: cluster centres [K, D]
    """
    # initial cluster centres
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    prototypes = torch.from_numpy(kmeans.fit(features.cpu().numpy()).cluster_centers_).to(features.device)
    
    for _ in range(max_iter):
        # distance matrix
        dist = torch.cdist(features, prototypes)
        
        # Sinkhorn iterations
        P = torch.softmax(-dist / epsilon, dim=1)
        P = P / P.sum(dim=0, keepdim=True)
        P = P / P.sum(dim=1, keepdim=True)
        
        # update the cluster centres
        prototypes = torch.matmul(P.T, features) / P.sum(dim=0, keepdim=True).T
    
    return prototypes

def calculate_anomaly_score(features_list, prototypes_list, patch_size=4, fusion_method='average', threshold=0.5):
    """
    Anomaly score from several feature levels, each level on its own

    Args:
        features_list: list of feature maps, each [H, W, D]
        prototypes_list: list of prototype vectors per level, each [K, D]
        patch_size: patch size
        fusion_method: fusion method ('average', 'weighted', 'max', 'voting')
        threshold: binarisation threshold

    Returns:
        anomaly_map: anomaly score map [H, W]
    """
    # the first level fixes the output size
    final_H, final_W = features_list[0].shape[:2]
    layer_anomaly_maps = []
    
    # anomaly score of every level on its own
    for features, prototypes in zip(features_list, prototypes_list):
        H, W = features.shape[:2]
        layer_anomaly_map = np.zeros((H, W))
        
        # block-wise
        for i in range(0, H, patch_size):
            for j in range(0, W, patch_size):
                # the current block
                h_end = min(i + patch_size, H)
                w_end = min(j + patch_size, W)
                patch = features[i:h_end, j:w_end]
                
                # distance to every prototype
                patch_flat = patch.reshape(-1, patch.shape[-1])
                dist = torch.cdist(patch_flat, prototypes)
                min_dist = torch.min(dist, dim=1)[0]
                
                # fill the anomaly map
                layer_anomaly_map[i:h_end, j:w_end] = min_dist.reshape(h_end-i, w_end-j).cpu().numpy()
        
        # normalise the anomaly map of the level
        layer_anomaly_map = (layer_anomaly_map - layer_anomaly_map.min()) / (layer_anomaly_map.max() - layer_anomaly_map.min())
        
        # upsample the map of the level to the output size
        layer_anomaly_map = F.interpolate(
            torch.from_numpy(layer_anomaly_map).unsqueeze(0).unsqueeze(0),
            size=(final_H, final_W),
            mode='bilinear',
            align_corners=False
        ).squeeze().numpy()
        
        layer_anomaly_maps.append(layer_anomaly_map)
    
    # fuse the maps of the levels
    if fusion_method == 'average':
        # plain average
        final_anomaly_map = np.mean(layer_anomaly_maps, axis=0)
    
    elif fusion_method == 'weighted':
        # weighted average
        weights = [0.1, 0.2, 0.3, 0.4]  # the weights can be adjusted as needed
        final_anomaly_map = np.average(layer_anomaly_maps, axis=0, weights=weights)
    
    elif fusion_method == 'max':
        # maximum
        final_anomaly_map = np.max(layer_anomaly_maps, axis=0)
    
    elif fusion_method == 'voting':
        # voting (over the binarised maps)
        binary_maps = [(map > threshold).astype(np.float32) for map in layer_anomaly_maps]
        final_anomaly_map = np.mean(binary_maps, axis=0)
    
    else:
        raise ValueError(f"Unknown fusion method: {fusion_method}")
    
    return final_anomaly_map

def calculate_metrics(pred, target, threshold=0.5):
    """
    Compute the evaluation metrics

    Args:
        pred: prediction [H, W]
        target: ground truth [H, W]
        threshold: binarisation threshold
    """
    # prediction and ground truth must have the same size
    if pred.shape != target.shape:
        pred = F.interpolate(
            torch.from_numpy(pred).unsqueeze(0).unsqueeze(0),
            size=target.shape,
            mode='bilinear',
            align_corners=False
        ).squeeze().numpy()
    
    # turn prediction and target into binary images
    pred = (pred > threshold).astype(np.uint8)
    target = target.astype(np.uint8)
    
    # confusion matrix
    tn, fp, fn, tp = confusion_matrix(target.flatten(), pred.flatten()).ravel()
    
    # the metrics
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    # IoU
    intersection = np.logical_and(target, pred).sum()
    union = np.logical_or(target, pred).sum()
    iou = intersection / union if union > 0 else 0
    
    # Dice coefficient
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
    # settings
    num_prototypes, memory_bank_size = a.num_prototypes, a.memory_bank_size
    patch_size = 4  # patch size
    threshold = 0.7  # binarisation threshold
    fusion_methods = ['average', 'weighted', 'max', 'voting']
    
    # test dataset
    test_dataset = TestDataset(
        image_dir=a.test_images,
        mask_dir=a.test_masks,
        transform=transform,
        transform1=transform1,
        mask_transform=mask_transform
    )
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
    
    # memory bank dataset
    memory_dataset = MemoryBankDataset(
        image_dir=a.memory_images,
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
    
    # load the models
    checkpoint = torch.load(a.checkpoint, map_location=device)
    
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
    
    # memory bank features
    print("Extracting memory bank features...")
    memory_features = [[] for _ in range(4)]  # features of the four levels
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
                features = features[0].permute(1, 2, 0)  # [H, W, D]
                memory_features[i].append(features)
    
    # cluster every level
    print("Performing Sinkhorn K-means clustering for each layer...")
    prototypes = []
    for layer_features in memory_features:
        # flatten the feature maps of the level
        flattened_features = torch.cat([f.reshape(-1, f.shape[-1]) for f in layer_features], dim=0)
        # cluster the level
        layer_prototypes = sinkhorn_kmeans(flattened_features, num_prototypes)
        prototypes.append(layer_prototypes)
    
    # create the output folder
    output_dir = a.output_dir
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'original'), exist_ok=True)
    os.makedirs(os.path.join(output_dir, 'ground_truth'), exist_ok=True)
    
    # a sub-folder per fusion method
    for method in fusion_methods:
        os.makedirs(os.path.join(output_dir, f'anomaly_maps_{method}'), exist_ok=True)
    
    # evaluation metrics
    all_metrics = {method: [] for method in fusion_methods}
    all_preds = {method: [] for method in fusion_methods}
    all_targets = []
    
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
            # features of every level
            features_list = [features[0].permute(1, 2, 0) for features in combined_features]  # [H, W, D]
            
            # save the image and its label (once)
            img = x[0].cpu().permute(1, 2, 0).numpy()
            img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
            img = np.clip(img, 0, 1)
            plt.imsave(
                os.path.join(output_dir, 'original', img_name[0]),
                img
            )
            
            # read the label and save it
            target = y[0].numpy()
            plt.imsave(
                os.path.join(output_dir, 'ground_truth', img_name[0]),
                target,
                cmap='gray'
            )
            
            # evaluate every fusion method
            for method in fusion_methods:
                # anomaly score
                anomaly_map = calculate_anomaly_score(features_list, prototypes, patch_size, fusion_method=method, threshold=threshold)
                
                # Gaussian filter
                anomaly_map = gaussian_filter(anomaly_map, sigma=2)
                
                # normalise to [0, 1]
                anomaly_map = (anomaly_map - anomaly_map.min()) / (anomaly_map.max() - anomaly_map.min())
                
                # upsample the anomaly map to the size of the label
                anomaly_map_resized = F.interpolate(
                    torch.from_numpy(anomaly_map).unsqueeze(0).unsqueeze(0),
                    size=target.shape,
                    mode='bilinear',
                    align_corners=False
                ).squeeze().numpy()
                
                # save the upsampled anomaly map
                plt.imsave(
                    os.path.join(output_dir, f'anomaly_maps_{method}', img_name[0]),
                    anomaly_map_resized,
                    cmap='jet'
                )
                
                # metrics
                metrics = calculate_metrics(anomaly_map_resized, target, threshold)
                all_metrics[method].append(metrics)
                
                # predictions and labels for the confusion matrix
                all_preds[method].extend((anomaly_map_resized > threshold).astype(np.uint8).flatten())
            
            all_targets.extend(target.flatten())
    
    # mean metrics of every method, printed
    print("\nEvaluation Results for Different Fusion Methods:")
    print("-" * 70)
    
    # summary file of the results
    with open(os.path.join(output_dir, 'summary.txt'), 'w') as f:
        f.write("Evaluation Results Summary\n")
        f.write("=" * 50 + "\n\n")
        
        for method in fusion_methods:
            # mean metrics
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
            
            # prediction and label must have the same shape
            preds = np.array(all_preds[method])
            targets = np.array(all_targets)
            
            # confusion matrix
            plot_confusion_matrix(
                targets,
                preds,
                os.path.join(output_dir, f'confusion_matrix_{method}.png')
            )
            
            # save the detailed evaluation results
            with open(os.path.join(output_dir, f'evaluation_results_{method}.txt'), 'w') as method_f:
                method_f.write(f"Evaluation Results for {method.upper()} Fusion:\n")
                method_f.write("-" * 50 + "\n")
                for metric, value in avg_metrics.items():
                    method_f.write(f"{metric}: {value:.4f}\n")

if __name__ == '__main__':
    main()
