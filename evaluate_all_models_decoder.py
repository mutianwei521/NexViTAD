import os
import run_info
import sys
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import hiera
import hieraAdapter
import dinov2Projection
import hieraDecoder
from torch.utils.data import Dataset, DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score
import seaborn as sns
import random
from scipy.ndimage import gaussian_filter
import json
import traceback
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
        
        # parse the image name into defect type and id
        parts = img_name.replace('.png', '').split('-')
        defect_type = parts[2]  # e.g., 'broken_large'
        defect_id = parts[3]    # e.g., '002'
        
        # build the mask path
        mask_subdir = os.path.join(self.mask_dir, defect_type)
        mask_name = f"{defect_id}_mask.png"
        mask_path = os.path.join(mask_subdir, mask_name)
        
        img = Image.open(img_path).convert('RGB')
        mask = Image.open(mask_path).convert('L')
        
        return (
            self.transform(img),
            self.transform1(img),
            self.mask_transform(mask).squeeze(0).long(),
            img_name
        )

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
    
    # load all decoders
    decoders = []
    k = 0
    for decoder_state in checkpoint['decoders']:
        decoder = hieraDecoder.HierarchicalDecoder(num_classes=2).to(device)
        decoder.load_state_dict(decoder_state)
        decoders.append(decoder)
        k += 1
        if k > 10:
            break
    
    return hiera_model, dinov2_vits14, adapters, dino_projection, decoders, checkpoint['target_dirs']

def calculate_pixel_auc(pred, target):
    """Pixel-level AUC"""
    return roc_auc_score(target.flatten(), pred.flatten())

def calculate_ap(pred, target):
    """Average precision"""
    return average_precision_score(target.flatten(), pred.flatten())

def calculate_pro(pred, target, threshold=0.5):
    """Per-region overlap (PRO)"""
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

def calculate_metrics(pred, target, threshold=0.5):
    """Evaluation metrics"""
    pred_bin = (pred >= threshold).astype(np.uint8)
    target_bin = target.astype(np.uint8)
    
    tn, fp, fn, tp = confusion_matrix(target_bin.flatten(), pred_bin.flatten()).ravel()
    
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    intersection = np.logical_and(target_bin, pred_bin).sum()
    union = np.logical_or(target_bin, pred_bin).sum()
    iou = intersection / union if union > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'iou': iou
    }

def plot_confusion_matrix(y_true, y_pred, save_path):
    """Confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig(save_path)
    plt.close()

def ensemble_predictions(predictions, method='average'):
    """
    Ensemble the predictions of several decoders

    Args:
        predictions: list with the prediction of every decoder [B, 2, H, W]
        method: ensembling method, one of 'average', 'weighted', 'max', 'voting'

    Returns:
        the ensembled prediction [B, 2, H, W]
    """
    if method == 'average':
        # plain average
        return torch.mean(torch.stack(predictions), dim=0)
    
    elif method == 'weighted':
        # weighted average, the weights come from the confidence of every decoder
        weights = []
        for pred in predictions:
            probs = F.softmax(pred, dim=1)
            confidence = torch.max(probs, dim=1)[0].mean()
            weights.append(confidence)
        weights = F.softmax(torch.tensor(weights).to(device), dim=0)
        return torch.sum(torch.stack([w * p for w, p in zip(weights, predictions)]), dim=0)
    
    elif method == 'max':
        # maximum probability
        probs = [F.softmax(pred, dim=1) for pred in predictions]
        return torch.max(torch.stack(probs), dim=0)[0]
    
    elif method == 'voting':
        votes = torch.stack([torch.argmax(pred, dim=1) for pred in predictions])
        mode_result = torch.mode(votes, dim=0)[0]  # shape: [B, H, W]
        # one-hot, 2 channels
        one_hot = F.one_hot(mode_result, num_classes=2).permute(0, 3, 1, 2).float()
        return one_hot
    
    else:
        raise ValueError(f"Unknown ensemble method: {method}")

def evaluate_model(model_path, test_categories, output_dir, model_info, save_images=True):
    """Evaluate one model"""
    # output folder of the model
    model_dir = os.path.join(output_dir, model_info['folder_name'])
    os.makedirs(model_dir, exist_ok=True)
    
    # load the models
    hiera_model, dinov2_vits14, adapters, dino_projection, decoders, target_dirs = load_model(model_path)
    
    # evaluation mode
    hiera_model.eval()
    dinov2_vits14.eval()
    for adapter in adapters:
        adapter.eval()
    dino_projection.eval()
    for decoder in decoders:
        decoder.eval()
    
    # ensembling methods
    ensemble_methods = ['average', 'weighted', 'max', 'voting']
    
    # evaluation results
    all_metrics = {method: [] for method in ensemble_methods}
    all_preds = {method: [] for method in ensemble_methods}
    all_targets = []
    all_auc = {method: [] for method in ensemble_methods}
    all_ap = {method: [] for method in ensemble_methods}
    all_pro = {method: [] for method in ensemble_methods}
    
    for category in test_categories:
        print(f"\nEvaluating category: {category}")
        
        # test dataset
        test_dataset = TestDataset(
            image_dir=os.path.join("dataset/Train/mvtec_anomaly_detection", category, "images"),
            mask_dir=os.path.join("dataset/Train/mvtec_anomaly_detection", category, "ground_truth"),
            transform=transform,
            transform1=transform1,
            mask_transform=mask_transform
        )
        test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=0)
        
        # output folder of the category
        category_dir = os.path.join(model_dir, category)
        os.makedirs(category_dir, exist_ok=True)
        
        if save_images:
            os.makedirs(os.path.join(category_dir, 'original'), exist_ok=True)
            os.makedirs(os.path.join(category_dir, 'ground_truth'), exist_ok=True)
            for method in ensemble_methods:
                os.makedirs(os.path.join(category_dir, f'anomaly_maps_{method}'), exist_ok=True)
        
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
                
                # predict with every decoder
                decoder_predictions = []
                for decoder in decoders:
                    pred = decoder(*combined_features)
                    decoder_predictions.append(pred)
                
                # evaluate every ensembling method
                for method in ensemble_methods:
                    # ensembled prediction
                    ensemble_pred = ensemble_predictions(decoder_predictions, method)
                    pred = torch.softmax(ensemble_pred, dim=1)[0, 1].cpu().numpy()
                    
                    # Gaussian filter
                    pred = gaussian_filter(pred, sigma=2)
                    pred = (pred - pred.min()) / (pred.max() - pred.min())
                    
                    # save the image
                    if save_images:
                        # save the original image
                        img = x[0].cpu().permute(1, 2, 0).numpy()
                        img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
                        img = np.clip(img, 0, 1)
                        plt.imsave(
                            os.path.join(category_dir, 'original', img_name[0]),
                            img
                        )
                        
                        # save the label
                        target = y[0].numpy()
                        plt.imsave(
                            os.path.join(category_dir, 'ground_truth', img_name[0]),
                            target,
                            cmap='gray'
                        )
                        
                        # save the prediction
                        plt.imsave(
                            os.path.join(category_dir, f'anomaly_maps_{method}', img_name[0]),
                            pred,
                            cmap='jet'
                        )
                    
                    # metrics
                    metrics = calculate_metrics(pred, target)
                    auc = calculate_pixel_auc(pred, target)
                    ap = calculate_ap(pred, target)
                    pro = calculate_pro(pred, target)
                    
                    # update the list of metrics
                    all_metrics[method].append(metrics)
                    all_auc[method].append(auc)
                    all_ap[method].append(ap)
                    all_pro[method].append(pro)
                    all_preds[method].extend((pred > 0.5).astype(np.uint8).flatten())
                
                all_targets.extend(target.flatten())
    
    # mean metrics
    results = {}
    for method in ensemble_methods:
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
    
    # save the evaluation results
    final_results = {
        'model_info': model_info,
        'results': results
    }
    
    with open(os.path.join(model_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(final_results, f, indent=4)
    
    return results

def main():
    try:
        # base folder
        base_dir = sys.argv[1] if len(sys.argv) > 1 else "outputs_traverse2/mvtec_combinations"   # folder with the trained combinations
        if not os.path.exists(base_dir):
            print(f"Error: Base directory not found at {base_dir}")
            return
        
        # create the output folder
        output_dir = sys.argv[2] if len(sys.argv) > 2 else "outputs/model_evaluations_decoder"
        os.makedirs(output_dir, exist_ok=True)
        
        # whether images are saved
        save_images = True
        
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
                    'folder_name': folder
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
                        save_images=save_images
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
                    model_info['folder_name'],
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