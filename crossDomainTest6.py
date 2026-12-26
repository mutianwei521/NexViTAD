import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T
import hiera
import hieraAdapter
import dinov2Projection
import hieraDecoder
from torch.utils.data import Dataset, DataLoader
import os
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
import seaborn as sns
from scipy.ndimage import gaussian_filter
from datetime import datetime
import random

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

class MVTecDataset(Dataset):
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
        # e.g. bottle-test-broken_large-002.png -> broken_large/002_mask.png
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

class PseudoLabelHead(torch.nn.Module):
    """Pseudo-label head"""
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(in_channels, 64, kernel_size=1)
        self.conv2 = torch.nn.Conv2d(64, 32, kernel_size=1)
        self.conv3 = torch.nn.Conv2d(32, 2, kernel_size=1)  # 2 classes: normal and anomalous
        
        # upsampling layers
        self.upsample1 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.upsample2 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.upsample3 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.upsample4 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
    def forward(self, x):
        # first feature processing
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        
        # upsample to the target size (7x7 -> 224x224)
        x = self.upsample1(x)  # 7x7 -> 14x14
        x = self.upsample2(x)  # 14x14 -> 28x28
        x = self.upsample3(x)  # 28x28 -> 56x56
        x = self.upsample4(x)  # 56x56 -> 112x112
        x = self.upsample4(x)  # 112x112 -> 224x224
        
        return x

class SemiSupervisedDecoder(hieraDecoder.HierarchicalDecoder):
    """Decoder with a pseudo-label head"""
    def __init__(self, num_classes=2):
        super().__init__(num_classes)
        # add the pseudo-label head
        self.pseudo_head = PseudoLabelHead(4096)  # the input is assumed to have 256 channels
        
    def forward(self, *features):
        # original segmentation prediction
        seg_pred = super().forward(*features)
        # pseudo-label prediction
        pseudo_pred = self.pseudo_head(features[-1])  # the last feature level
        return seg_pred, pseudo_pred

def get_augmented_transform():
    """Data augmentation transforms"""
    return T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(10),
        T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        T.ColorJitter(brightness=0.2, contrast=0.2),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def generate_pseudo_labels(pseudo_pred, confidence_threshold=0.7):
    """Generate pseudo-labels

    Args:
        pseudo_pred: prediction of the pseudo-label head [B, 2, H, W]
        confidence_threshold: confidence threshold
    """
    probs = F.softmax(pseudo_pred, dim=1)
    max_probs, pseudo_labels = torch.max(probs, dim=1)
    mask = (max_probs > confidence_threshold).float()
    return pseudo_labels, mask

def calculate_semi_supervised_loss(seg_pred, pseudo_pred, target, pseudo_labels, mask, alpha=0.5, confidence_threshold=0.7):
    """Semi-supervised loss

    Args:
        seg_pred: segmentation prediction [B, 2, H, W]
        pseudo_pred: pseudo-label prediction [B, 2, H, W]
        target: ground truth [B, H, W]
        pseudo_labels: pseudo-labels [B, H, W]
        mask: confidence mask [B, H, W]
        alpha: weight of the loss on the unlabelled data
        confidence_threshold: confidence threshold; only pixels with a probability above it enter the loss
    """
    # cross-entropy on the labelled data
    # labeled_loss = F.cross_entropy(seg_pred, target)
    
    # confidence of the prediction
    probs = F.softmax(pseudo_pred, dim=1)
    max_probs, _ = torch.max(probs, dim=1)
    
    # mask of the confident pixels
    high_conf_mask = (max_probs > confidence_threshold).float()
    
    # original mask and confidence mask together
    final_mask = mask * high_conf_mask
    
    # cross-entropy on the unlabelled data (confident pixels only)
    unlabeled_ce_loss = (F.cross_entropy(seg_pred, pseudo_labels, reduction='none') * final_mask).mean()
    
    # consistency loss (confident pixels only)
    consistency_loss = (F.mse_loss(seg_pred, pseudo_pred, reduction='none') * final_mask).mean()
    
    # total loss
    total_loss = alpha * (unlabeled_ce_loss + consistency_loss)
    
    return total_loss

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

def train_and_evaluate(target_dirs, unlabeled_dirs=None, num_epochs=50, batch_size=1, export_interval=10, show_visualization=True):
    """
    Train and evaluate the model

    Args:
        target_dirs: list of labelled domain folders, each entry an (image_dir, mask_dir) tuple
        unlabeled_dirs: list of unlabelled domain folders, each entry an image_dir
        num_epochs: number of training epochs
        batch_size: batch size
        export_interval: epochs between two model exports
        show_visualization: whether to show the training images
    """
    # create the output folder
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"outputs_traverse3/training_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # dataset and data loader
    datasets = []
    dataloaders = []
    for img_dir, mask_dir in target_dirs:
        dataset = MVTecDataset(
            image_dir=img_dir,
            mask_dir=mask_dir,
            transform=transform,
            transform1=transform1,
            mask_transform=mask_transform
        )
        datasets.append(dataset)
        dataloaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0))
    
    # unlabelled dataset (if given)
    unlabeled_datasets = []
    unlabeled_dataloaders = []
    if unlabeled_dirs:
        for img_dir in unlabeled_dirs:
            dataset = UnlabeledDataset(
                image_dir=img_dir,
                transform=transform,
                transform1=transform1
            )
            unlabeled_datasets.append(dataset)
            unlabeled_dataloaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0))
    
    # load the shared encoder models
    hiera_model = hiera.hiera_huge_224(pretrained=True, checkpoint="mae_in1k_ft_in1k").to(device).eval()
    dinov2_vits14 = dinov2Projection.load_dinov2_vits14().to(device).eval()
    
    # shared adapters and projection
    bottleneck_dim = 64
    hiera_features_shapes = [256, 512, 1024, 2048]
    adapters = [hieraAdapter.HieraAdapter(dim, bottleneck_dim).to(device) for dim in hiera_features_shapes]
    dino_projection = dinov2Projection.DinoFeatureProjection(input_dim=384).to(device)
    
    # one decoder per domain
    decoders = []  # source decoders
    semi_decoders = []  # semi-supervised decoders of the target domains
    
    # plain decoders for the source domains
    for _ in range(len(target_dirs)):  # target_dirs are the source domains
        decoder = hieraDecoder.HierarchicalDecoder(num_classes=2).to(device)
        decoders.append(decoder)
    
    # one semi-supervised decoder per target domain
    if unlabeled_dirs:  # unlabeled_dirs are the target domains
        for _ in range(len(unlabeled_dirs)):
            semi_decoder = SemiSupervisedDecoder(num_classes=2).to(device)
            semi_decoders.append(semi_decoder)
    
    # training settings
    optimizer = torch.optim.Adam([
        {'params': adapter.parameters()} for adapter in adapters
    ] + [
        {'params': dino_projection.parameters()}
    ] + [
        {'params': decoder.parameters()} for decoder in decoders
    ] + [
        {'params': decoder.parameters()} for decoder in semi_decoders
    ], lr=1e-4)
    
    criterion = torch.nn.CrossEntropyLoss()
    
    # figure with the training images (if requested)
    if show_visualization:
        plt.ion()
        num_rows = (len(target_dirs) + 1) // 2  # round up
        fig, axes = plt.subplots(num_rows, 6, figsize=(6, 1*num_rows))  # smaller images
        fig.suptitle('Training Progress', fontsize=8)  # smaller title font
        
        # subplot titles
        image_titles = ['Original', 'GT', 'Pred']
        for i in range(num_rows):
            for j in range(6):
                if i*2 + j//3 < len(target_dirs):  # never more subplots than domains
                    axes[i, j].axis('off')
                    if j % 3 == 0:
                        axes[i, j].set_title(f'Domain {i*2 + j//3 + 1}\n{image_titles[j%3]}', fontsize=6)  # smaller title font
                    else:
                        axes[i, j].set_title(image_titles[j%3], fontsize=6)  # smaller title font
        
        plt.tight_layout(pad=0.5)  # less space between the subplots
        plt.draw()
        plt.pause(0.1)
    
    # training loop
    for epoch in range(num_epochs):
        # training mode
        for adapter in adapters:
            adapter.train()
        dino_projection.train()
        for decoder in decoders:
            decoder.train()
        for decoder in semi_decoders:
            decoder.train()
        
        running_loss = 0.0
        for (labeled_batches, unlabeled_batches) in zip(zip(*dataloaders), zip(*unlabeled_dataloaders)):
            # source data (labelled)
            total_loss = 0
            for domain_idx, batch in enumerate(labeled_batches):
                x, x_s, y, _ = batch
                x = x.to(device)
                x_s = x_s.to(device)
                y = y.to(device)
                
                # extract features
                with torch.no_grad():
                    _, hiera_features = hiera_model(x, return_intermediates=True)
                    dinov2_output = dinov2_vits14.forward_features(x_s)
                    dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(batch_size, patch_h, patch_w, -1)
                
                # process the features
                refined_features = [hieraAdapter.process_features(f, a) for f, a in zip(hiera_features, adapters)]
                dino_features_resized = [F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=s, mode='bilinear', align_corners=False).permute(0, 2, 3, 1) 
                                       for s in [(56, 56), (28, 28), (14, 14), (7, 7)]]
                projected_dino = dino_projection(*dino_features_resized)
                combined_features = [torch.cat([r, p], dim=-1).permute(0, 3, 1, 2) for r, p in zip(refined_features, projected_dino)]
                
                # predict with the source decoders
                seg_pred = decoders[domain_idx](*combined_features)
                
                # source loss
                loss = criterion(seg_pred, y)
                total_loss += loss
            
            # target data (unlabelled)
            if unlabeled_dataloaders:
                for domain_idx, batch in enumerate(unlabeled_batches):
                    x, x_s, _ = batch
                    x = x.to(device)
                    x_s = x_s.to(device)
                    
                    # extract features
                    with torch.no_grad():
                        _, hiera_features = hiera_model(x, return_intermediates=True)
                        dinov2_output = dinov2_vits14.forward_features(x_s)
                        dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(batch_size, patch_h, patch_w, -1)
                    
                    # process the features
                    refined_features = [hieraAdapter.process_features(f, a) for f, a in zip(hiera_features, adapters)]
                    dino_features_resized = [F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=s, mode='bilinear', align_corners=False).permute(0, 2, 3, 1) 
                                           for s in [(56, 56), (28, 28), (14, 14), (7, 7)]]
                    projected_dino = dino_projection(*dino_features_resized)
                    combined_features = [torch.cat([r, p], dim=-1).permute(0, 3, 1, 2) for r, p in zip(refined_features, projected_dino)]
                    
                    # predict with the semi-supervised decoder of the target domain
                    seg_pred, pseudo_pred = semi_decoders[domain_idx](*combined_features)
                    
                    # pseudo-labels
                    pseudo_labels, mask = generate_pseudo_labels(pseudo_pred)
                    
                    # target loss
                    unlabeled_loss = calculate_semi_supervised_loss(
                        seg_pred, pseudo_pred, None, pseudo_labels, mask
                    )
                    total_loss += unlabeled_loss
            
            # mean loss
            total_loss = total_loss / (len(target_dirs) + (len(unlabeled_dirs) if unlabeled_dirs else 0))
            
            # backpropagation
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item() * x.size(0)
        
        epoch_loss = running_loss / sum(len(dataset) for dataset in datasets)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")
        
        # example images at the end of every epoch (if requested)
        if show_visualization:
            with torch.no_grad():
                for domain_idx, (dataset, decoder) in enumerate(zip(datasets, decoders)):
                    sample = next(iter(DataLoader(dataset, batch_size=1, shuffle=True)))
                    x, x_s, y, _ = sample
                    x = x.to(device)
                    x_s = x_s.to(device)
                    y = y.to(device)
                    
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
                    
                    # prediction
                    seg_pred = decoder(*combined_features)
                    pred = torch.softmax(seg_pred, dim=1)[0, 1].cpu().numpy()
                    
                    # row and column of the subplot
                    row = domain_idx // 2
                    col_start = (domain_idx % 2) * 3
                    
                    # show the image
                    img = x[0].cpu().permute(1, 2, 0).numpy()
                    img = (img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]))
                    img = np.clip(img, 0, 1)
                    axes[row, col_start].imshow(img)
                    
                    mask = y[0].cpu().numpy()
                    axes[row, col_start + 1].imshow(mask, cmap='gray')
                    
                    axes[row, col_start + 2].imshow(pred, cmap='jet')
                
                fig.suptitle(f'Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}', fontsize=10)
                plt.draw()
                plt.pause(0.1)
        
        # save the model and the evaluation from time to time
        if (epoch + 1) % export_interval == 0:
            # save the model
            model_path = os.path.join(output_dir, f'model_epoch_{epoch+1}.pth')
            torch.save({
                'adapters': [a.state_dict() for a in adapters],
                'dino_proj': dino_projection.state_dict(),
                'decoders': [d.state_dict() for d in decoders],
                'semi_decoders': [d.state_dict() for d in semi_decoders],
                'target_dirs': target_dirs
            }, model_path)
            
            # evaluation results and images only after the last epoch
            # if epoch == num_epochs - 1:
            #     evaluate_model(
            #         model_path,
            #         target_dirs,
            #         output_dir,
            #         epoch + 1
            #     )
    
    if show_visualization:
        plt.ioff()
        plt.close('all')  # close all figure windows
        plt.show()
    
    # save the final model and its evaluation
    final_model_path = os.path.join(output_dir, 'final_model.pth')
    torch.save({
        'adapters': [a.state_dict() for a in adapters],
        'dino_proj': dino_projection.state_dict(),
        'decoders': [d.state_dict() for d in decoders],  # source decoders
        'semi_decoders': [d.state_dict() for d in semi_decoders],  # semi-supervised decoders of the target domains
        'target_dirs': target_dirs
    }, final_model_path)
    
    # evaluate the final model
    evaluate_model(
        final_model_path,
        target_dirs,
        output_dir,
        'final'
    )

def evaluate_model(model_path, target_dirs, output_dir, epoch):
    """
    Evaluate the model

    Args:
        model_path: file with the model weights
        target_dirs: list of domain folders
        output_dir: output folder
        epoch: current epoch
    """
    # folder of the evaluation results
    eval_dir = os.path.join(output_dir, f'evaluation_epoch_{epoch}')
    os.makedirs(eval_dir, exist_ok=True)
    
    # load the models
    checkpoint = torch.load(model_path)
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
    
    # one decoder per domain
    decoders = []
    for i in range(len(target_dirs)):
        decoder = hieraDecoder.HierarchicalDecoder(num_classes=2).to(device)
        decoder.load_state_dict(checkpoint['decoders'][i])
        decoders.append(decoder)
    
    # evaluate every domain
    all_metrics = []
    for domain_idx, ((img_dir, mask_dir), decoder) in enumerate(zip(target_dirs, decoders)):
        print(f"\nEvaluating Domain {domain_idx + 1}")
        
        # dataset and data loader
        dataset = MVTecDataset(
            image_dir=img_dir,
            mask_dir=mask_dir,
            transform=transform,
            transform1=transform1,
            mask_transform=mask_transform
        )
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        
        # create the output folder
        domain_dir = os.path.join(eval_dir, f'domain_{domain_idx+1}')
        os.makedirs(domain_dir, exist_ok=True)
        
        # evaluation mode
        decoder.eval()
        for adapter in adapters:
            adapter.eval()
        dino_projection.eval()
        
        # collect predictions and labels
        all_preds = []
        all_targets = []
        
        # every image of the dataset
        with torch.no_grad():
            for batch_idx, (x, x_s, y, img_name) in enumerate(dataloader):
                x = x.to(device)
                x_s = x_s.to(device)
                y = y.to(device)
                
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
                
                # prediction (with the plain decoder: one output)
                seg_pred = decoder(*combined_features)
                pred = torch.softmax(seg_pred, dim=1)[0, 1].cpu().numpy()
                
                # Gaussian filter
                pred = gaussian_filter(pred, sigma=2)
                
                # normalise
                pred = (pred - pred.min()) / (pred.max() - pred.min())
                
                # save the prediction
                plt.imsave(
                    os.path.join(domain_dir, f'{img_name[0]}'),
                    pred,
                    cmap='jet'
                )
                
                # collect predictions and labels
                all_preds.extend((pred > 0.5).astype(np.uint8).flatten())
                all_targets.extend(y.cpu().numpy().flatten())
        
        # metrics
        metrics = calculate_metrics(np.array(all_preds), np.array(all_targets))
        all_metrics.append(metrics)
        
        # confusion matrix
        plot_confusion_matrix(
            np.array(all_targets),
            np.array(all_preds),
            os.path.join(domain_dir, 'confusion_matrix.png')
        )
    
    # save the evaluation results
    with open(os.path.join(eval_dir, 'evaluation_results.txt'), 'w') as f:
        f.write(f"Evaluation Results for Epoch {epoch}\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("Training Domains:\n")
        for i, (img_dir, mask_dir) in enumerate(target_dirs):
            f.write(f"Domain {i+1}:\n")
            f.write(f"  Images: {img_dir}\n")
            f.write(f"  Masks: {mask_dir}\n\n")
        
        f.write("\nEvaluation Metrics:\n")
        f.write("-" * 50 + "\n")
        for i, metrics in enumerate(all_metrics):
            f.write(f"\nDomain {i+1}:\n")
            for metric, value in metrics.items():
                f.write(f"{metric}: {value:.4f}\n")

class UnlabeledDataset(Dataset):
    """Unlabelled dataset"""
    def __init__(self, image_dir, transform, transform1):
        self.image_dir = image_dir
        self.transform = transform
        self.transform1 = transform1
        self.images = sorted([f for f in os.listdir(image_dir) if f.endswith('.png')])
    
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

# if __name__ == '__main__':
#     # example
#     target_dirs = [
#         ("dataset/Train/Sx", "dataset/Train/Sgt"),
#         ("dataset/Train/Ts1", "dataset/Train/Tgt1"),
#         ("dataset/Train/Ts2", "dataset/Train/Tgt2")
#     ]
    
#     train_and_evaluate(target_dirs)
