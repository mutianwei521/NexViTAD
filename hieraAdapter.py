import torch
import torch.nn as nn

# # 确定设备（CUDA 或 CPU）
# device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# print(f"Using device: {device}")

class HieraAdapter(nn.Module):
    def __init__(self, input_dim, bottleneck_dim):
        super(HieraAdapter, self).__init__()
        self.down_proj = nn.Linear(input_dim, bottleneck_dim)  # 下投影
        self.activation = nn.GELU()  # 激活函数
        self.up_proj = nn.Linear(bottleneck_dim, input_dim)  # 上投影
        self.out_dim = input_dim  # Add output dimension attribute

    def forward(self, x):
        # 下投影
        x_down = self.down_proj(x)
        x_down = self.activation(x_down)  # 激活
        x_up = self.up_proj(x_down)  # 上投影
        output = x + x_up  # 跳跃连接
        return output
        
# 处理四个特征图
def process_features(features, adapter):
    # 通过适配器进行精炼
    refined_features = adapter(features) 
    return refined_features

# # 假设四个特征张量
# feature_1 = torch.randn(1, 56, 56, 256)  # shape: [1, 56, 56, 256]
# feature_2 = torch.randn(1, 28, 28, 512)  # shape: [1, 28, 28, 512]
# feature_3 = torch.randn(1, 14, 14, 1024) # shape: [1, 14, 14, 1024]
# feature_4 = torch.randn(1, 7, 7, 2048)   # shape: [1, 7, 7, 2048]

# # 假设我们选择瓶颈维度为 64
# bottleneck_dim = 64

# # 创建 HieraAdapter 实例
# adapter_1 = HieraAdapter(256, bottleneck_dim)
# adapter_2 = HieraAdapter(512, bottleneck_dim)
# adapter_3 = HieraAdapter(1024, bottleneck_dim)
# adapter_4 = HieraAdapter(2048, bottleneck_dim)



# # 处理每个特征张量
# refined_feature_1 = process_features(feature_1, adapter_1)
# refined_feature_2 = process_features(feature_2, adapter_2)
# refined_feature_3 = process_features(feature_3, adapter_3)
# refined_feature_4 = process_features(feature_4, adapter_4)

# # 输出精炼后的特征形状
# print(refined_feature_1.shape)  # torch.Size([1, 56, 56, 256])
# print(refined_feature_2.shape)  # torch.Size([1, 28, 28, 512])
# print(refined_feature_3.shape)  # torch.Size([1, 14, 14, 1024])
# print(refined_feature_4.shape)  # torch.Size([1, 7, 7, 2048])
