# -*- coding: utf-8 -*-
from __future__ import print_function, division
import os
import argparse
import warnings
warnings.filterwarnings('ignore')
# 强制禁用 tokenizer 并行警告
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch import nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.datasets.folder import default_loader
from transformers import CLIPProcessor, CLIPModel, ViTModel, ViTImageProcessor
from scipy.stats import pearsonr, spearmanr
from tensorboardX import SummaryWriter
import nni
from nni.utils import merge_parameter
# ========================================
# 参数配置（默认适配你的CSV路径，支持预训练模型加载）
# ========================================
def init_args():
    parser = argparse.ArgumentParser()
    # 1. 数据集路径（默认你的CSV和图片路径）
    parser.add_argument('--path_to_images', type=str, default='/root/autodl-tmp/TAD66K')  # 你的图片目录
    parser.add_argument('--path_to_train_csv', type=str, default='/root/autodl-tmp/labels/labels/unmerge/train')  # 你的训练CSV目录
    parser.add_argument('--path_to_test_csv', type=str, default='/root/autodl-tmp/labels/labels/unmerge/test')   # 你的测试CSV目录
    # 2. 实验与模型配置
    parser.add_argument('--experiment_dir_name', type=str, default='./exp_custom')  # 日志/模型保存目录
    parser.add_argument('--num_epoch', type=int, default=30)  # 训练轮数
    parser.add_argument('--batch_size', type=int, default=32)  # 批次大小（根据GPU显存调整）
    parser.add_argument('--num_workers', type=int, default=32)  # 数据加载线程数
    parser.add_argument('--gpu_id', type=str, default='0')  # 指定GPU
    parser.add_argument('--pretrained_model_path', type=str, default='best_model_srcc0.7084.pth')  # 预训练模型路径（如./best_model_srcc0.7084.pth）
    # 3. 模型路径配置
    parser.add_argument('--clip_model_name', type=str, default='/root/clip_model')  # CLIP模型目录
    parser.add_argument('--vit_model_name', type=str, default='/root/vit-base-patch16-384')  # ViT模型目录
    # 4. 超参数
    parser.add_argument('--temperature', type=float, default=16.0)  # 温度参数
    parser.add_argument('--vit_lr', type=float, default=2e-5)  # ViT学习率
    parser.add_argument('--rgb_lr', type=float, default=4e-5)  # RGB模块学习率
    parser.add_argument('--head_lr', type=float, default=4e-5)  # 预测头学习率
    parser.add_argument('--attention_lr', type=float, default=5e-5)  # 注意力模块学习率
    parser.add_argument('--ema_decay', type=float, default=0.988)  # EMA衰减系数
    parser.add_argument('--unfreeze_vit_layers', type=int, default=12)  # 解冻ViT最后N层（0=全冻结）
    parser.add_argument('--unfreeze_clip_layers', type=int, default=12)  # 解冻CLIP视觉最后N层（0=全冻结）
    # 5. 强制禁用AVA，仅用自定义数据集
    parser.add_argument('--dataset_type', type=str, default='tad', choices=['tad'])  # 仅保留tad选项
    return parser.parse_args()

opt = init_args()
os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_id
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
# ========================================
# 提示词定义（仅保留小类+美学提示词，移除大类）
# ========================================
# 小类主题（与你的CSV文件名对应）
small_themes = [
    "flower","tree","bird","cat","dog","art","bridge","car","city","food","garden","house","music","street",
    "black","blue","green","grey","orange","pink","white","yellow","family","holiday","people","portrait",
    "water","sunset","sun","snow","sky","sea","scene","river","park","nature","lake","clouds","citysky",
    "beach","light","macro","moon","night","old","summer","winter"
]
# 美学提示词（自动对应分数>5=high，≤5=low）
aesthetic_prompts = ["high aesthetic quality", "low aesthetic quality"]

# 小类提示词模板
small_prompt_templates = {
    "flower": "This image features flowers, blossoms, or floral arrangements",
    "tree": "This image shows trees, forests, or arboreal scenes",
    "bird": "This image depicts birds, avian species, or flying creatures",
    "cat": "This image portrays cats, felines, or domestic pets",
    "dog": "This image shows dogs, canines, or loyal companions",
    "art": "This image features artwork, paintings, or creative expressions",
    "bridge": "This image captures bridges, crossings, or architectural spans",
    "car": "This image depicts cars, vehicles, or automobiles",
    "city": "This image shows urban cityscapes, buildings, or metropolitan areas",
    "food": "This image features food, cuisine, or edible items",
    "garden": "This image portrays gardens, cultivated plants, or outdoor spaces",
    "house": "This image shows houses, homes, or residential buildings",
    "music": "This image relates to music, instruments, or performances",
    "street": "This image captures streets, roads, or urban pathways",
    "black": "This image emphasizes black tones, darkness, or monochromatic themes",
    "blue": "This image features blue hues, skies, or oceanic elements",
    "green": "This image highlights green colors, nature, or foliage",
    "grey": "This image uses grey shades, neutrality, or muted tones",
    "orange": "This image incorporates orange colors, warmth, or autumnal vibes",
    "pink": "This image features pink tones, softness, or feminine elements",
    "white": "This image emphasizes white colors, purity, or minimalism",
    "yellow": "This image highlights yellow hues, brightness, or sunny themes",
    "family": "This image portrays family gatherings, relatives, or home life",
    "holiday": "This image captures holidays, celebrations, or festive events",
    "people": "This image shows groups of people, crowds, or social scenes",
    "portrait": "This image features portraits, close-ups of faces, or individuals",
    "water": "This image depicts water bodies, rivers, or aquatic scenes",
    "sunset": "This image captures sunsets, dusk, or evening skies",
    "sun": "This image features the sun, daylight, or sunny weather",
    "snow": "This image shows snow, winter landscapes, or frozen scenes",
    "sky": "This image portrays skies, clouds, or atmospheric views",
    "sea": "This image captures seas, oceans, or marine environments",
    "scene": "This image depicts general scenes, vistas, or environments",
    "river": "This image features rivers, streams, or flowing water",
    "park": "This image shows parks, green spaces, or recreational areas",
    "nature": "This image captures natural elements, wilderness, or outdoors",
    "lake": "This image depicts lakes, ponds, or still water bodies",
    "clouds": "This image features clouds, weather patterns, or sky formations",
    "citysky": "This image shows city skylines, urban horizons, or night views",
    "beach": "This image captures beaches, shores, or coastal areas",
    "light": "This image emphasizes lighting effects, illumination, or glows",
    "macro": "This image uses macro photography, close-up details, or micro views",
    "moon": "This image features the moon, lunar phases, or night skies",
    "night": "This image captures nighttime scenes, darkness, or nocturnal views",
    "old": "This image shows old, rusty, weathered objects or antique items",
    "summer": "This image evokes summer vibes, warmth, beaches, or seasonal activities",
    "winter": "This image captures winter scenes, cold weather, snow, or holiday vibes"
}

# 生成CLIP提示词（仅小类+美学）
def generate_clip_prompts(dataset_type='tad'):
    prompts = [small_prompt_templates[k] for k in small_themes]  # 小类提示词
    prompts += aesthetic_prompts  # 美学提示词
    return prompts

# ========================================
# 数据集（仅加载小类CSV，自动划分美学标签，修复尺寸问题）
# ========================================
class CustomDataset(Dataset):
    def __init__(self, csv_dir, img_dir, if_train=True, dataset_type='tad'):
        self.img_dir = img_dir
        self.if_train = if_train
        self.dataset_type = dataset_type

        # ViT预处理（384x384，训练时数据增强）
        self.vit_transform = transforms.Compose([
            transforms.RandomResizedCrop(384, scale=(0.8, 1.0)) if if_train else transforms.Resize((384, 384)),
            transforms.RandomHorizontalFlip() if if_train else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        # 原始图像统一到512x512（用于RGB模块）
        self.raw_transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor()
        ])

        self.data = []
        # 仅加载小类CSV（无需high/low_aesthetic.csv）
        for theme in small_themes:
            csv_path = os.path.join(csv_dir, f"{theme}.csv")
            if not os.path.exists(csv_path):
                print(f"Warning: 小类CSV {csv_path} 不存在，跳过")
                continue
            
            # 读取CSV并过滤无效数据
            df = pd.read_csv(csv_path)
            # 检查必要列
            if 'image' not in df.columns or 'score' not in df.columns:
                print(f"Warning: {csv_path} 缺少image或score列，跳过")
                continue
            # 过滤非数字分数（排除NaN/Inf）
            df = df[df['score'].apply(
                lambda x: isinstance(x, (int, float)) and not pd.isna(x) and not np.isinf(x)
            )]
            if df.empty:
                print(f"Warning: {csv_path} 过滤后无有效数据，跳过")
                continue
            
            # 仅保留需要的列
            df = df[['image', 'score']].copy()
            df['small_theme'] = theme  # 标记小类主题
            self.data.append(df)

        # 检查是否加载到数据
        if not self.data:
            raise ValueError(f"Error: {csv_dir} 目录下无有效小类CSV，请检查文件路径和格式")
        self.data = pd.concat(self.data, ignore_index=True)

        # 打印数据统计（方便调试）
        print(f"\n成功加载数据集：")
        print(f"  目录：{csv_dir}")
        print(f"  总样本数：{len(self.data)}")
        print(f"  分数范围：min={self.data['score'].min():.2f}, max={self.data['score'].max():.2f}, mean={self.data['score'].mean():.2f}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, row['image'])
        try:
            # 加载图像并预处理
            img = default_loader(img_path)
            vit_img = self.vit_transform(img)  # ViT输入：(3, 384, 384)
            raw_img = self.raw_transform(img)  # RGB模块输入：(3, 512, 512)
            score = float(row['score'])  # 原始分数（1-10）
            return vit_img, raw_img, score
        except Exception as e:
            print(f"Error: 加载图像 {img_path} 失败：{str(e)}")
            # 返回默认值避免训练中断
            vit_img = torch.zeros(3, 384, 384)
            raw_img = torch.zeros(3, 512, 512)
            return vit_img, raw_img, 5.0  # 默认分数5.0

# 数据加载collate函数（过滤无效样本）
def custom_collate_fn(batch):
    # 过滤None样本
    batch = [b for b in batch if b is not None]
    if not batch:
        raise ValueError("Error: 批次中无有效样本，请检查图像路径和格式")
    vit_imgs, raw_imgs, scores = zip(*batch)
    return torch.stack(vit_imgs), torch.stack(raw_imgs), torch.tensor(scores, dtype=torch.float32)

# ========================================
# 工具模块（RGB转HSV、EMA、注意力）
# ========================================
# RGB转HSV（GPU友好）
def rgb2hsv_torch(rgb):
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx = torch.max(rgb, dim=1)[0]
    mn = torch.min(rgb, dim=1)[0]
    df = mx - mn
    h = torch.zeros_like(mx)
    s = torch.zeros_like(mx)
    v = mx

    # 计算色相H
    mask_df = df > 0
    mask_r = (r == mx) & mask_df
    h[mask_r] = (60 * (g - b)[mask_r] / df[mask_r] + 360) % 360
    mask_g = (g == mx) & mask_df
    h[mask_g] = (60 * (b - r)[mask_g] / df[mask_g] + 120) % 360
    mask_b = (b == mx) & mask_df
    h[mask_b] = (60 * (r - g)[mask_b] / df[mask_b] + 240) % 360
    h = h / 360.0  # 归一化到[0,1]

    # 计算饱和度S
    s = torch.where(mx > 0, df / mx, s)
    return torch.stack([h, s, v], dim=1)

# EMA模块（模型权重平滑）
class EMA:
    def __init__(self, model, decay):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self.register()

    def register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                new_avg = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_avg.clone()

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}

# 空间注意力模块（ViT特征优化）
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        concat = torch.cat([avg_pool, max_pool], dim=1)
        attn = self.sigmoid(self.conv(concat))
        return x * attn, attn

# 跨模态注意力融合模块（动态权重）
class CrossModalAttention(nn.Module):
    def __init__(self, modal_dims, hidden_dim=256, num_heads=4):
        super().__init__()
        self.modal_num = len(modal_dims)
        self.hidden_dim = hidden_dim

        # 各模态特征投影层（统一维度到hidden_dim）
        self.proj_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ) for in_dim in modal_dims
        ])

        # 多头自注意力
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # 融合后输出优化
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )

    def forward(self, modal_features):
        # 1. 各模态特征投影
        proj_feats = []
        for feat, proj in zip(modal_features, self.proj_layers):
            if len(feat.shape) == 1:
                feat = feat.unsqueeze(1)  # 确保输入为(B, in_dim)
            proj_feat = proj(feat)  # (B, hidden_dim)
            proj_feats.append(proj_feat)

        # 2. 构建注意力输入（B, 模态数, hidden_dim）
        attn_input = torch.stack(proj_feats, dim=1)

        # 3. 多头自注意力计算
        attn_output, attn_weights = self.attn(attn_input, attn_input, attn_input)

        # 4. 动态权重计算与特征融合
        modal_weights = attn_weights.mean(dim=1)  # (B, 模态数)
        modal_weights = F.softmax(modal_weights, dim=1)  # 归一化权重
        fused_feat = (attn_output * modal_weights.unsqueeze(-1)).sum(dim=1)  # (B, hidden_dim)

        # 5. 输出优化
        fused_feat = self.output_layer(fused_feat)
        return fused_feat, modal_weights

# ========================================
# 模型定义（动态融合ViT+CLIP+RGB）
# ========================================
class CLIPThemeExtractor(nn.Module):
    def __init__(self, model_name_or_path, dataset_type='tad'):
        super().__init__()
        print(f"\n加载CLIP模型：{model_name_or_path}")
        self.clip = CLIPModel.from_pretrained(model_name_or_path)

        # 验证CLIP配置
        self.clip_image_size = self.clip.config.vision_config.image_size
        print(f"CLIP视觉配置：hidden_size={self.clip.config.vision_config.hidden_size}, input_size={self.clip_image_size}x{self.clip_image_size}")

        # 预计算文本嵌入（小类+美学提示词）
        processor = CLIPProcessor.from_pretrained(model_name_or_path, use_fast=True)
        clip_prompts = generate_clip_prompts(dataset_type)
        with torch.no_grad():
            inputs = processor(text=clip_prompts, return_tensors="pt", padding=True)
            inputs = {k: v.to('cpu') for k, v in inputs.items()}
            text_embeds = self.clip.get_text_features(** inputs)
            text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)  # 归一化
            logit_scale = self.clip.logit_scale.exp()

        # 注册为缓冲区（不参与训练）
        self.register_buffer('text_embeds', text_embeds.to('cpu'))
        self.register_buffer('logit_scale', logit_scale.unsqueeze(0).to('cpu'))

        # 冻结文本编码器，解冻视觉最后N层（根据参数配置）
        for p in self.clip.text_model.parameters():
            p.requires_grad = False
        total_clip_layers = len(self.clip.vision_model.encoder.layers)
        unfreeze_layers = opt.unfreeze_clip_layers
        for i, layer in enumerate(self.clip.vision_model.encoder.layers):
            if i >= (total_clip_layers - unfreeze_layers):
                for p in layer.parameters():
                    p.requires_grad = True
                print(f"CLIP视觉层 {i+1}：解冻（参与训练）")
            else:
                for p in layer.parameters():
                    p.requires_grad = False
                print(f"CLIP视觉层 {i+1}：冻结（不参与训练）")

    def forward(self, pixel_values):
        # 提取图像嵌入并计算与文本的相似度
        image_embeds = self.clip.get_image_features(pixel_values=pixel_values)
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        text_embeds = self.text_embeds.to(image_embeds.device)
        logits = image_embeds @ text_embeds.T
        logits = logits * self.logit_scale.to(image_embeds.device)
        return logits

class RGBEvaluator(nn.Module):
    def __init__(self):
        super().__init__()
        # RGB特征提取
        self.avgpool = nn.AdaptiveAvgPool2d((12, 12))
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU()
        )
        self.fc = nn.Linear(64 * 12 * 12, 128)
        self.out = nn.Linear(131, 10)  # 128(RGB特征)+3(HSV统计)=131

    def forward(self, x):
        # 下采样到64x64（用于HSV计算）
        x_small = F.interpolate(x, (64, 64), mode='bilinear', align_corners=False)
        # RGB特征提取
        x_temp = self.avgpool(x)  # (B, 3, 12, 12)
        conv_feat = self.conv(x_temp).view(x.size(0), -1)  # (B, 64*12*12)
        conv_feat = self.fc(conv_feat)  # (B, 128)
        # HSV统计特征（和谐度、饱和度、亮度）
        hsv = rgb2hsv_torch(x_small)  # (B, 3, 64, 64)
        harmony = hsv[:, 0].std(dim=(1,2))  # 色相标准差（和谐度）
        saturation = hsv[:, 1].mean(dim=(1,2))  # 饱和度均值
        brightness = hsv[:, 2].mean(dim=(1,2))  # 亮度均值
        # 拼接特征并输出
        color_feat = torch.cat([conv_feat, harmony.unsqueeze(1), saturation.unsqueeze(1), brightness.unsqueeze(1)], dim=1)
        return self.out(color_feat)  # (B, 10)

class APN(nn.Module):
    def __init__(self, clip_model_name_or_path, vit_model_name, dataset_type='tad'):
        super().__init__()
        # 1. ViT主干网络（解冻最后N层）
        self.vit = ViTModel.from_pretrained(
            vit_model_name,
            local_files_only=True,
            from_tf=False,
            load_in_8bit=False,
            ignore_mismatched_sizes=True
        )
        self.vit_config = self.vit.config
        self.vit_hidden_size = self.vit_config.hidden_size  # 768
        # 解冻ViT最后N层（根据参数配置）
        total_vit_layers = len(self.vit.encoder.layer)
        unfreeze_layers = opt.unfreeze_vit_layers
        for i, layer in enumerate(self.vit.encoder.layer):
            if i >= (total_vit_layers - unfreeze_layers):
                for p in layer.parameters():
                    p.requires_grad = True
                print(f"ViT层 {i+1}：解冻（参与训练）")
            else:
                for p in layer.parameters():
                    p.requires_grad = False
                print(f"ViT层 {i+1}：冻结（不参与训练）")

        # 2. 其他模块
        self.spatial_attn = SpatialAttention(kernel_size=7)  # ViT空间注意力
        self.clip_theme = CLIPThemeExtractor(clip_model_name_or_path, dataset_type=dataset_type)  # CLIP主题提取
        self.rgb = RGBEvaluator()  # RGB特征提取

        # 3. 跨模态注意力融合（ViT+RGB+CLIP）
        self.num_clip_prompts = len(generate_clip_prompts(dataset_type))
        modal_dims = [self.vit_hidden_size, 10, self.num_clip_prompts]  # 各模态维度
        self.cross_modal_attn = CrossModalAttention(
            modal_dims=modal_dims,
            hidden_dim=256,
            num_heads=4
        )

        # 4. 评分预测头（输出1-10分）
        self.head = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 1), nn.Sigmoid()
        )

    def forward(self, vit_pixel_values, raw_images, clip_pixel_values):
        # 1. ViT特征提取（带空间注意力）
        vit_outputs = self.vit(pixel_values=vit_pixel_values)
        patch_feats = vit_outputs.last_hidden_state[:, 1:, :]  # 去除cls token：(B, 576, 768)
        patch_feat_map = patch_feats.permute(0, 2, 1).view(-1, self.vit_hidden_size, 24, 24)  # (B, 768, 24, 24)
        attn_feat_map, attn_map = self.spatial_attn(patch_feat_map)
        vit_feat = torch.mean(attn_feat_map, dim=(2, 3))  # (B, 768)

        # 2. CLIP主题特征（归一化权重）
        with torch.no_grad():
            clip_logits = self.clip_theme(clip_pixel_values)
        clip_feat = F.softmax(clip_logits, dim=1)  # (B, num_clip_prompts)

        # 3. RGB特征提取
        rgb_feat = self.rgb(raw_images)  # (B, 10)

        # 4. 跨模态动态融合
        modal_features = [vit_feat, rgb_feat, clip_feat]
        fused_feat, modal_weights = self.cross_modal_attn(modal_features)  # (B, 256), (B, 3)

        # 5. 评分预测（缩放到1-10分）
        score = self.head(fused_feat) * 10.0

        if self.training:
            return clip_logits, score, attn_map, modal_weights  # 训练时返回额外信息
        else:
            return clip_logits, score  # 测试时仅返回必要结果

# ========================================
# 训练工具函数（损失计算、指标统计）
# ========================================
def total_loss(student_logits, score, teacher_logits, true_score, T):
    # KL散度（CLIP主题对齐）
    student_soft = F.log_softmax(student_logits / T, dim=1)
    teacher_soft = F.softmax(teacher_logits / T, dim=1)
    kl_loss = T**2 * F.kl_div(student_soft, teacher_soft, reduction='batchmean')

    # MSE损失（分数回归）
    score = torch.clamp(score, 1.0, 10.0)  # 限制分数在1-10
    mse_loss = F.mse_loss(score.view(-1), true_score.view(-1))
    # 总损失（KL权重0.3，MSE权重0.7）
    return 1 * kl_loss * 5e4 + 1 * mse_loss

# 平均指标记录器
class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = self.avg = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count else 0.0

# 安全计算相关系数（避免NaN）
def safe_corrcoef(preds, labels):
    preds = np.array(preds, dtype=np.float64)
    labels = np.array(labels, dtype=np.float64)
    # 过滤无效值
    mask = np.isfinite(preds) & np.isfinite(labels)
    preds, labels = preds[mask], labels[mask]
    # 避免样本数不足或方差为0
    if len(preds) < 2 or np.std(preds) == 0 or np.std(labels) == 0:
        return 0.0, 0.0
    # 计算LCC（皮尔逊）和SRCC（斯皮尔曼）
    lcc = pearsonr(preds, labels)[0]
    srcc = spearmanr(preds, labels)[0]
    return lcc, srcc

# ========================================
# 模型目录检查工具（确保CLIP/ViT模型完整）
# ========================================
def find_model_dir(base_dir):
    required_files = {
        "config": "config.json",
        "preprocessor": ["preprocessor_config.json", "processor_config.json"],
        "weight": ["model.safetensors", "pytorch_model.bin"]
    }
    print(f"\n检查模型目录：{base_dir}")

    def is_complete_dir(check_dir):
        has_config = os.path.exists(os.path.join(check_dir, required_files["config"]))
        has_preprocessor = any(os.path.exists(os.path.join(check_dir, f)) for f in required_files["preprocessor"])
        has_weight = any(os.path.exists(os.path.join(check_dir, f)) for f in required_files["weight"])
        return has_config and has_preprocessor and has_weight, (has_config, has_preprocessor, has_weight)

    # 检查当前目录
    is_complete, (has_config, has_preprocessor, has_weight) = is_complete_dir(base_dir)
    if is_complete:
        print(f" ✅ 当前目录为完整模型目录")
        return base_dir

    # 检查一级子目录
    print(f" ⚠️ 当前目录不完整（配置：{has_config}，预处理：{has_preprocessor}，权重：{has_weight}）")
    subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    if not subdirs:
        raise FileNotFoundError(f"❌ {base_dir} 无一级子目录，且当前目录不完整")
    
    for subdir in subdirs:
        subdir_path = os.path.join(base_dir, subdir)
        is_sub_complete, _ = is_complete_dir(subdir_path)
        if is_sub_complete:
            print(f" ✅ 找到完整模型子目录：{subdir_path}")
            return subdir_path

    # 未找到完整目录
    raise FileNotFoundError(f"❌ 未在 {base_dir} 及其一级子目录中找到完整模型（需包含config、preprocessor、weight文件）")

# ========================================
# 训练与验证流程
# ========================================
def train_one_epoch(params, model, loader, clip_processor, optimizer, scheduler, scaler, ema, writer, epoch):
    model.train()
    losses = AverageMeter()
    T = params['temperature']
    # 记录模态权重（用于分析）
    vit_weight_avg = AverageMeter()
    rgb_weight_avg = AverageMeter()
    clip_weight_avg = AverageMeter()

    for batch in tqdm(loader, desc=f"Train Epoch {epoch+1}/{params['num_epoch']}", leave=False):
        vit_imgs, raw_imgs, scores = batch
        # 数据分发到GPU
        vit_imgs = vit_imgs.to(device, non_blocking=True)
        raw_imgs = raw_imgs.to(device, non_blocking=True)
        scores = scores.to(device, non_blocking=True)

        # CLIP输入处理（适配CLIP图像尺寸）
        clip_inputs = clip_processor(images=raw_imgs, return_tensors="pt", padding=True)
        clip_inputs = {k: v.to(device, non_blocking=True) for k, v in clip_inputs.items()}

        # 教师模型（CLIP）输出
        with torch.no_grad():
            teacher_logits = model.clip_theme(clip_inputs['pixel_values'])

        # 学生模型输出与损失计算（混合精度训练）
        with torch.cuda.amp.autocast():
            student_logits, pred_score, _, modal_weights = model(vit_imgs, raw_imgs, clip_inputs['pixel_values'])
            loss = total_loss(student_logits, pred_score, teacher_logits, scores, T)

        # 优化步骤
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 梯度剪裁
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if ema:
            ema.update()

        # 更新指标
        batch_size = vit_imgs.size(0)
        losses.update(loss.item(), batch_size)
        vit_weight_avg.update(modal_weights[:, 0].mean().item(), batch_size)
        rgb_weight_avg.update(modal_weights[:, 1].mean().item(), batch_size)
        clip_weight_avg.update(modal_weights[:, 2].mean().item(), batch_size)

    # 记录TensorBoard日志
    writer.add_scalar('Train/Loss', losses.avg, epoch)
    writer.add_scalar('Train/ViT_Weight', vit_weight_avg.avg, epoch)
    writer.add_scalar('Train/RGB_Weight', rgb_weight_avg.avg, epoch)
    writer.add_scalar('Train/CLIP_Weight', clip_weight_avg.avg, epoch)
    writer.add_scalar('Train/LR', optimizer.param_groups[0]['lr'], epoch)
    print(f"Train Epoch {epoch+1} | Loss: {losses.avg:.4f} | ViT Weight: {vit_weight_avg.avg:.3f} | RGB Weight: {rgb_weight_avg.avg:.3f} | CLIP Weight: {clip_weight_avg.avg:.3f}")

def validate(params, model, loader, clip_processor, ema, writer, epoch):
    if ema:
        ema.apply_shadow()  # 应用EMA权重
    model.eval()
    losses = AverageMeter()
    preds = []
    trues = []
    T = params['temperature']

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Val Epoch {epoch+1}/{params['num_epoch']}", leave=False):
            vit_imgs, raw_imgs, scores = batch
            vit_imgs = vit_imgs.to(device, non_blocking=True)
            raw_imgs = raw_imgs.to(device, non_blocking=True)
            scores = scores.to(device, non_blocking=True)

            # CLIP输入处理
            clip_inputs = clip_processor(images=raw_imgs, return_tensors="pt", padding=True)
            clip_inputs = {k: v.to(device, non_blocking=True) for k, v in clip_inputs.items()}

            # 计算损失与预测分数
            teacher_logits = model.clip_theme(clip_inputs['pixel_values'])
            student_logits, pred_score = model(vit_imgs, raw_imgs, clip_inputs['pixel_values'])
            loss = total_loss(student_logits, pred_score, teacher_logits, scores, T)

            # 收集预测与真实分数
            preds.append(pred_score.cpu().numpy().flatten())
            trues.append(scores.cpu().numpy().flatten())
            losses.update(loss.item(), vit_imgs.size(0))

    # 恢复原模型权重
    if ema:
        ema.restore()

    # 计算评估指标
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    lcc, srcc = safe_corrcoef(preds, trues)

    # 记录日志
    writer.add_scalar('Val/Loss', losses.avg, epoch)
    writer.add_scalar('Val/LCC', lcc, epoch)
    writer.add_scalar('Val/SRCC', srcc, epoch)
    print(f"Val Epoch {epoch+1} | Loss: {losses.avg:.4f} | LCC: {lcc:.4f} | SRCC: {srcc:.4f}")

    # NNI调参（可选）
    try:
        nni.report_intermediate_result({'default': srcc, 'lcc': lcc, 'val_loss': losses.avg})
    except:
        pass

    return losses.avg, lcc, srcc

# ========================================
# 主训练流程
# ========================================
def start_train(params):
    # 1. 初始化CLIP与ViT模型目录（确保完整性）
    print("="*50)
    print("初始化模型目录")
    print("="*50)
    clip_path = find_model_dir(params['clip_model_name'])
    vit_path = find_model_dir(params['vit_model_name'])

    # 2. 加载处理器
    clip_processor = CLIPProcessor.from_pretrained(clip_path, use_fast=True)
    vit_processor = ViTImageProcessor.from_pretrained(vit_path)

    # 3. 加载数据集
    print("\n" + "="*50)
    print("加载数据集")
    print("="*50)
    train_ds = CustomDataset(params['path_to_train_csv'], params['path_to_images'], if_train=True)
    test_ds = CustomDataset(params['path_to_test_csv'], params['path_to_images'], if_train=False)
    # 数据加载器
    train_loader = DataLoader(
        train_ds, batch_size=params['batch_size'], shuffle=True,
        num_workers=params['num_workers'], collate_fn=custom_collate_fn,
        pin_memory=True, persistent_workers=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=params['batch_size'], shuffle=False,
        num_workers=params['num_workers'], collate_fn=custom_collate_fn,
        pin_memory=True, persistent_workers=True
    )

    # 4. 初始化模型
    print("\n" + "="*50)
    print("初始化模型")
    print("="*50)
    model = APN(clip_path, vit_path, dataset_type=params['dataset_type']).to(device)
    # 加载预训练模型（核心修改：过滤不匹配的层，保留有效预训练参数）
    if params['pretrained_model_path'] and os.path.exists(params['pretrained_model_path']):
        print(f"加载预训练模型：{params['pretrained_model_path']}")
        checkpoint = torch.load(params['pretrained_model_path'], map_location=device)
        
        # 提取检查点中的状态字典（支持普通权重、EMA权重、原始参数字典）
        if 'ema_state_dict' in checkpoint:
            checkpoint_state_dict = checkpoint['ema_state_dict']
            print("检测到EMA权重，优先加载EMA状态")
        elif 'state_dict' in checkpoint:
            checkpoint_state_dict = checkpoint['state_dict']
        else:
            checkpoint_state_dict = checkpoint  # 原始参数字典
        
        # 获取当前模型的状态字典（用于形状匹配）
        model_state_dict = model.state_dict()
        filtered_state_dict = {}  # 存储形状匹配的权重
        
        # 过滤不匹配的层
        for name, param in checkpoint_state_dict.items():
            # 只保留当前模型中存在且形状一致的参数
            if name in model_state_dict and model_state_dict[name].shape == param.shape:
                filtered_state_dict[name] = param
            else:
                # 打印不匹配的层（方便调试，但不中断加载）
                if name not in model_state_dict:
                    print(f"跳过：检查点包含模型中不存在的层 {name}")
                else:
                    print(f"跳过：形状不匹配 {name}（模型：{model_state_dict[name].shape}，检查点：{param.shape}）")
        
        # 加载过滤后的权重（strict=False允许部分层不加载）
        model.load_state_dict(filtered_state_dict, strict=False)
        print(f"✅ 成功加载 {len(filtered_state_dict)}/{len(model_state_dict)} 个有效预训练参数")
    elif params['pretrained_model_path']:
        raise FileNotFoundError(f"Error: 预训练模型路径 {params['pretrained_model_path']} 不存在")

    # 5. 优化器与调度器（保持原参数不变）
    print("\n" + "="*50)
    print("初始化优化器")
    print("="*50)
    optimizer = optim.Adam([
        {'params': model.vit.parameters(), 'lr': params['vit_lr']},
        {'params': model.spatial_attn.parameters(), 'lr': params['attention_lr']},
        {'params': model.rgb.parameters(), 'lr': params['rgb_lr']},
        {'params': model.cross_modal_attn.parameters(), 'lr': params['attention_lr']},
        {'params': model.head.parameters(), 'lr': params['head_lr']},
        # CLIP视觉层（已解冻部分）学习率降低10倍
        {'params': [p for n, p in model.clip_theme.clip.vision_model.named_parameters() if p.requires_grad],
         'lr': params['vit_lr'] * 0.1}
    ])
    # 余弦退火调度器（保持原参数）
    total_steps = len(train_loader) * params['num_epoch']
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    # 混合精度训练（保持原参数）
    scaler = torch.cuda.amp.GradScaler()
    # EMA（如果启用，保持原参数）
    ema = EMA(model, decay=params['ema_decay']) if params['ema_decay'] > 0 else None
    if ema:
        print(f"启用EMA，衰减系数：{params['ema_decay']}")

    # 6. TensorBoard日志（保持原逻辑）
    writer = SummaryWriter(os.path.join(params['experiment_dir_name'], 'logs'))
    best_srcc = -1.0  # 最佳SRCC指标（用于保存模型）

    # 7. 开始训练（保持原训练逻辑不变）
    print("\n" + "="*50)
    print("开始训练")
    print("="*50)
    for epoch in range(params['num_epoch']):
        # 训练一轮
        train_one_epoch(params, model, train_loader, clip_processor, optimizer, scheduler, scaler, ema, writer, epoch)
        # 验证一轮
        val_loss, val_lcc, val_srcc = validate(params, model, test_loader, clip_processor, ema, writer, epoch)
        # 保存最佳模型（基于SRCC）
        if val_srcc > best_srcc:
            best_srcc = val_srcc
            best_model_path = os.path.join(params['experiment_dir_name'], f"best_model_srcc{val_srcc:.4f}.pth")
            # 保存权重（包含EMA权重）
            save_dict = {
                'state_dict': model.state_dict(),
                'epoch': epoch,
                'srcc': val_srcc,
                'lcc': val_lcc
            }
            if ema:
                save_dict['ema_state_dict'] = ema.shadow
            torch.save(save_dict, best_model_path)
            print(f" ✅ 保存最佳模型到：{best_model_path}")

    # 训练结束
    writer.close()
    print("\n" + "="*50)
    print("训练完成")
    print("="*50)
    print(f"最佳SRCC：{best_srcc:.4f}")
    print(f"最佳模型路径：{best_model_path}")
    # NNI报告最终结果
    try:
        nni.report_final_result({'default': best_srcc, 'best_epoch': epoch+1})
    except:
        pass

# ========================================
# 入口函数
# ========================================
if __name__ == "__main__":
    # 合并参数（支持NNI调参）
    try:
        tuner_params = nni.get_next_parameter()
        if not isinstance(tuner_params, dict):
            tuner_params = dict(tuner_params)
    except Exception:
        tuner_params = {}
    params = merge_parameter(vars(opt), tuner_params)
    # 创建实验目录
    os.makedirs(params['experiment_dir_name'], exist_ok=True)
    # 开始训练
    start_train(params)