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
        
        # 解析图像名称以获取缺陷类型和ID
        # 例如：bottle-test-broken_large-002.png -> broken_large/002_mask.png
        parts = img_name.replace('.png', '').split('-')
        defect_type = parts[2]  # e.g., 'broken_large'
        defect_id = parts[3]    # e.g., '002'
        
        # 构建掩码路径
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
    """伪标签生成头"""
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(in_channels, 64, kernel_size=1)
        self.conv2 = torch.nn.Conv2d(64, 32, kernel_size=1)
        self.conv3 = torch.nn.Conv2d(32, 2, kernel_size=1)  # 2个类别：正常和异常
        
        # 添加上采样层
        self.upsample1 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.upsample2 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.upsample3 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.upsample4 = torch.nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        
    def forward(self, x):
        # 初始特征处理
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        
        # 上采样到目标大小 (7x7 -> 224x224)
        x = self.upsample1(x)  # 7x7 -> 14x14
        x = self.upsample2(x)  # 14x14 -> 28x28
        x = self.upsample3(x)  # 28x28 -> 56x56
        x = self.upsample4(x)  # 56x56 -> 112x112
        x = self.upsample4(x)  # 112x112 -> 224x224
        
        return x

class SemiSupervisedDecoder(hieraDecoder.HierarchicalDecoder):
    """带有伪标签生成功能的解码器"""
    def __init__(self, num_classes=2):
        super().__init__(num_classes)
        # 添加伪标签生成头
        self.pseudo_head = PseudoLabelHead(4096)  # 假设输入通道数为256
        
    def forward(self, *features):
        # 原始分割预测
        seg_pred = super().forward(*features)
        # 伪标签预测
        pseudo_pred = self.pseudo_head(features[-1])  # 使用最后一层特征
        return seg_pred, pseudo_pred

def get_augmented_transform():
    """获取数据增强转换"""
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
    """生成伪标签
    
    Args:
        pseudo_pred: 伪标签头的预测结果 [B, 2, H, W]
        confidence_threshold: 置信度阈值
    """
    probs = F.softmax(pseudo_pred, dim=1)
    max_probs, pseudo_labels = torch.max(probs, dim=1)
    mask = (max_probs > confidence_threshold).float()
    return pseudo_labels, mask

def calculate_semi_supervised_loss(seg_pred, pseudo_pred, target, pseudo_labels, mask, alpha=0.5, confidence_threshold=0.7):
    """计算半监督学习损失
    
    Args:
        seg_pred: 分割预测 [B, 2, H, W]
        pseudo_pred: 伪标签预测 [B, 2, H, W]
        target: 真实标签 [B, H, W]
        pseudo_labels: 伪标签 [B, H, W]
        mask: 置信度掩码 [B, H, W]
        alpha: 无标签损失的权重
        confidence_threshold: 置信度阈值，只有预测概率大于此阈值的像素才参与损失计算
    """
    # 有标签数据的交叉熵损失
    # labeled_loss = F.cross_entropy(seg_pred, target)
    
    # 计算预测的置信度
    probs = F.softmax(pseudo_pred, dim=1)
    max_probs, _ = torch.max(probs, dim=1)
    
    # 创建高置信度掩码
    high_conf_mask = (max_probs > confidence_threshold).float()
    
    # 结合原始掩码和高置信度掩码
    final_mask = mask * high_conf_mask
    
    # 无标签数据的交叉熵损失（只计算高置信度像素）
    unlabeled_ce_loss = (F.cross_entropy(seg_pred, pseudo_labels, reduction='none') * final_mask).mean()
    
    # 一致性损失（只计算高置信度像素）
    consistency_loss = (F.mse_loss(seg_pred, pseudo_pred, reduction='none') * final_mask).mean()
    
    # 总损失
    total_loss = alpha * (unlabeled_ce_loss + consistency_loss)
    
    return total_loss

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

def train_and_evaluate(target_dirs, unlabeled_dirs=None, num_epochs=50, batch_size=1, export_interval=10, show_visualization=True):
    """
    训练和评估模型
    
    Args:
        target_dirs: 有标签的目标域目录列表，每个元素为 (image_dir, mask_dir) 元组
        unlabeled_dirs: 无标签的目标域目录列表，每个元素为 image_dir
        num_epochs: 训练轮数
        batch_size: 批次大小
        export_interval: 模型保存间隔
        show_visualization: 是否显示训练过程中的可视化图像
    """
    # 创建输出目录
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"outputs_traverse3/training_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建数据集和数据加载器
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
    
    # 创建无标签数据集（如果提供）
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
    
    # 加载共享编码器模型
    hiera_model = hiera.hiera_huge_224(pretrained=True, checkpoint="mae_in1k_ft_in1k").to(device).eval()
    dinov2_vits14 = dinov2Projection.load_dinov2_vits14().to(device).eval()
    
    # 初始化共享适配器和投影
    bottleneck_dim = 64
    hiera_features_shapes = [256, 512, 1024, 2048]
    adapters = [hieraAdapter.HieraAdapter(dim, bottleneck_dim).to(device) for dim in hiera_features_shapes]
    dino_projection = dinov2Projection.DinoFeatureProjection(input_dim=384).to(device)
    
    # 为每个目标域初始化解码器
    decoders = []  # 源域解码器
    semi_decoders = []  # 目标域半监督解码器
    
    # 为源域创建普通解码器
    for _ in range(len(target_dirs)):  # target_dirs 是源域
        decoder = hieraDecoder.HierarchicalDecoder(num_classes=2).to(device)
        decoders.append(decoder)
    
    # 为每个目标域创建半监督解码器
    if unlabeled_dirs:  # unlabeled_dirs 是目标域
        for _ in range(len(unlabeled_dirs)):
            semi_decoder = SemiSupervisedDecoder(num_classes=2).to(device)
            semi_decoders.append(semi_decoder)
    
    # 训练设置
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
    
    # 创建可视化窗口（如果需要）
    if show_visualization:
        plt.ion()
        num_rows = (len(target_dirs) + 1) // 2  # 向上取整
        fig, axes = plt.subplots(num_rows, 6, figsize=(6, 1*num_rows))  # 减小图像大小
        fig.suptitle('Training Progress', fontsize=8)  # 减小标题字体
        
        # 设置子图标题
        image_titles = ['Original', 'GT', 'Pred']
        for i in range(num_rows):
            for j in range(6):
                if i*2 + j//3 < len(target_dirs):  # 确保不超出domain数量
                    axes[i, j].axis('off')
                    if j % 3 == 0:
                        axes[i, j].set_title(f'Domain {i*2 + j//3 + 1}\n{image_titles[j%3]}', fontsize=6)  # 减小标题字体
                    else:
                        axes[i, j].set_title(image_titles[j%3], fontsize=6)  # 减小标题字体
        
        plt.tight_layout(pad=0.5)  # 减小子图之间的间距
        plt.draw()
        plt.pause(0.1)
    
    # 训练循环
    for epoch in range(num_epochs):
        # 设置模型为训练模式
        for adapter in adapters:
            adapter.train()
        dino_projection.train()
        for decoder in decoders:
            decoder.train()
        for decoder in semi_decoders:
            decoder.train()
        
        running_loss = 0.0
        for (labeled_batches, unlabeled_batches) in zip(zip(*dataloaders), zip(*unlabeled_dataloaders)):
            # 处理源域数据（有标签数据）
            total_loss = 0
            for domain_idx, batch in enumerate(labeled_batches):
                x, x_s, y, _ = batch
                x = x.to(device)
                x_s = x_s.to(device)
                y = y.to(device)
                
                # 提取特征
                with torch.no_grad():
                    _, hiera_features = hiera_model(x, return_intermediates=True)
                    dinov2_output = dinov2_vits14.forward_features(x_s)
                    dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(batch_size, patch_h, patch_w, -1)
                
                # 处理特征
                refined_features = [hieraAdapter.process_features(f, a) for f, a in zip(hiera_features, adapters)]
                dino_features_resized = [F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=s, mode='bilinear', align_corners=False).permute(0, 2, 3, 1) 
                                       for s in [(56, 56), (28, 28), (14, 14), (7, 7)]]
                projected_dino = dino_projection(*dino_features_resized)
                combined_features = [torch.cat([r, p], dim=-1).permute(0, 3, 1, 2) for r, p in zip(refined_features, projected_dino)]
                
                # 使用源域解码器进行预测
                seg_pred = decoders[domain_idx](*combined_features)
                
                # 计算源域损失
                loss = criterion(seg_pred, y)
                total_loss += loss
            
            # 处理目标域数据（无标签数据）
            if unlabeled_dataloaders:
                for domain_idx, batch in enumerate(unlabeled_batches):
                    x, x_s, _ = batch
                    x = x.to(device)
                    x_s = x_s.to(device)
                    
                    # 提取特征
                    with torch.no_grad():
                        _, hiera_features = hiera_model(x, return_intermediates=True)
                        dinov2_output = dinov2_vits14.forward_features(x_s)
                        dinov2_features = dinov2_output['x_norm_patchtokens'].reshape(batch_size, patch_h, patch_w, -1)
                    
                    # 处理特征
                    refined_features = [hieraAdapter.process_features(f, a) for f, a in zip(hiera_features, adapters)]
                    dino_features_resized = [F.interpolate(dinov2_features.permute(0, 3, 1, 2), size=s, mode='bilinear', align_corners=False).permute(0, 2, 3, 1) 
                                           for s in [(56, 56), (28, 28), (14, 14), (7, 7)]]
                    projected_dino = dino_projection(*dino_features_resized)
                    combined_features = [torch.cat([r, p], dim=-1).permute(0, 3, 1, 2) for r, p in zip(refined_features, projected_dino)]
                    
                    # 使用目标域的半监督解码器进行预测
                    seg_pred, pseudo_pred = semi_decoders[domain_idx](*combined_features)
                    
                    # 生成伪标签
                    pseudo_labels, mask = generate_pseudo_labels(pseudo_pred)
                    
                    # 计算目标域损失
                    unlabeled_loss = calculate_semi_supervised_loss(
                        seg_pred, pseudo_pred, None, pseudo_labels, mask
                    )
                    total_loss += unlabeled_loss
            
            # 计算平均损失
            total_loss = total_loss / (len(target_dirs) + (len(unlabeled_dirs) if unlabeled_dirs else 0))
            
            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            
            running_loss += total_loss.item() * x.size(0)
        
        epoch_loss = running_loss / sum(len(dataset) for dataset in datasets)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {epoch_loss:.4f}")
        
        # 在每个epoch结束时显示示例图片（如果需要）
        if show_visualization:
            with torch.no_grad():
                for domain_idx, (dataset, decoder) in enumerate(zip(datasets, decoders)):
                    sample = next(iter(DataLoader(dataset, batch_size=1, shuffle=True)))
                    x, x_s, y, _ = sample
                    x = x.to(device)
                    x_s = x_s.to(device)
                    y = y.to(device)
                    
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
                    
                    # 预测
                    seg_pred = decoder(*combined_features)
                    pred = torch.softmax(seg_pred, dim=1)[0, 1].cpu().numpy()
                    
                    # 计算行和列索引
                    row = domain_idx // 2
                    col_start = (domain_idx % 2) * 3
                    
                    # 显示图像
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
        
        # 定期保存模型和评估结果
        if (epoch + 1) % export_interval == 0:
            # 保存模型
            model_path = os.path.join(output_dir, f'model_epoch_{epoch+1}.pth')
            torch.save({
                'adapters': [a.state_dict() for a in adapters],
                'dino_proj': dino_projection.state_dict(),
                'decoders': [d.state_dict() for d in decoders],
                'semi_decoders': [d.state_dict() for d in semi_decoders],
                'target_dirs': target_dirs
            }, model_path)
            
            # 只在最后一个epoch保存评估结果和图像
            # if epoch == num_epochs - 1:
            #     evaluate_model(
            #         model_path,
            #         target_dirs,
            #         output_dir,
            #         epoch + 1
            #     )
    
    if show_visualization:
        plt.ioff()
        plt.close('all')  # 关闭所有图像窗口
        plt.show()
    
    # 保存最终模型和评估结果
    final_model_path = os.path.join(output_dir, 'final_model.pth')
    torch.save({
        'adapters': [a.state_dict() for a in adapters],
        'dino_proj': dino_projection.state_dict(),
        'decoders': [d.state_dict() for d in decoders],  # 源域解码器
        'semi_decoders': [d.state_dict() for d in semi_decoders],  # 目标域半监督解码器
        'target_dirs': target_dirs
    }, final_model_path)
    
    # 评估最终模型
    evaluate_model(
        final_model_path,
        target_dirs,
        output_dir,
        'final'
    )

def evaluate_model(model_path, target_dirs, output_dir, epoch):
    """
    评估模型性能
    
    Args:
        model_path: 模型文件路径
        target_dirs: 目标域目录列表
        output_dir: 输出目录
        epoch: 当前轮次
    """
    # 创建评估结果目录
    eval_dir = os.path.join(output_dir, f'evaluation_epoch_{epoch}')
    os.makedirs(eval_dir, exist_ok=True)
    
    # 加载模型
    checkpoint = torch.load(model_path)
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
    
    # 为每个目标域创建解码器
    decoders = []
    for i in range(len(target_dirs)):
        decoder = hieraDecoder.HierarchicalDecoder(num_classes=2).to(device)
        decoder.load_state_dict(checkpoint['decoders'][i])
        decoders.append(decoder)
    
    # 评估每个域
    all_metrics = []
    for domain_idx, ((img_dir, mask_dir), decoder) in enumerate(zip(target_dirs, decoders)):
        print(f"\nEvaluating Domain {domain_idx + 1}")
        
        # 创建数据集和数据加载器
        dataset = MVTecDataset(
            image_dir=img_dir,
            mask_dir=mask_dir,
            transform=transform,
            transform1=transform1,
            mask_transform=mask_transform
        )
        dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        
        # 创建输出目录
        domain_dir = os.path.join(eval_dir, f'domain_{domain_idx+1}')
        os.makedirs(domain_dir, exist_ok=True)
        
        # 设置模型为评估模式
        decoder.eval()
        for adapter in adapters:
            adapter.eval()
        dino_projection.eval()
        
        # 收集预测和标签
        all_preds = []
        all_targets = []
        
        # 处理数据集中的每张图片
        with torch.no_grad():
            for batch_idx, (x, x_s, y, img_name) in enumerate(dataloader):
                x = x.to(device)
                x_s = x_s.to(device)
                y = y.to(device)
                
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
                
                # 预测（使用原始解码器，只有一个输出）
                seg_pred = decoder(*combined_features)
                pred = torch.softmax(seg_pred, dim=1)[0, 1].cpu().numpy()
                
                # 应用高斯滤波
                pred = gaussian_filter(pred, sigma=2)
                
                # 归一化
                pred = (pred - pred.min()) / (pred.max() - pred.min())
                
                # 保存预测图
                plt.imsave(
                    os.path.join(domain_dir, f'{img_name[0]}'),
                    pred,
                    cmap='jet'
                )
                
                # 收集预测和标签
                all_preds.extend((pred > 0.5).astype(np.uint8).flatten())
                all_targets.extend(y.cpu().numpy().flatten())
        
        # 计算评估指标
        metrics = calculate_metrics(np.array(all_preds), np.array(all_targets))
        all_metrics.append(metrics)
        
        # 绘制混淆矩阵
        plot_confusion_matrix(
            np.array(all_targets),
            np.array(all_preds),
            os.path.join(domain_dir, 'confusion_matrix.png')
        )
    
    # 保存评估结果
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
    """无标签数据集"""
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
#     # 示例用法
#     target_dirs = [
#         ("dataset/Train/Sx", "dataset/Train/Sgt"),
#         ("dataset/Train/Ts1", "dataset/Train/Tgt1"),
#         ("dataset/Train/Ts2", "dataset/Train/Tgt2")
#     ]
    
#     train_and_evaluate(target_dirs)
