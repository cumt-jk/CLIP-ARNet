# -*- coding: utf-8 -*-
from __future__ import print_function, division
import os
import argparse
import warnings
warnings.filterwarnings('ignore')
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
from sklearn.model_selection import train_test_split


class SiLU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_ch, in_ch, kernel_size=kernel_size, stride=stride, 
            padding=padding, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.silu1 = SiLU()
        
        self.pointwise = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.silu2 = SiLU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.bn1(x)
        x = self.silu1(x)
        x = self.pointwise(x)
        x = self.bn2(x)
        return self.silu2(x)


def init_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--path_to_images', type=str, default='/root/autodl-tmp/TAD66K')
    parser.add_argument('--path_to_train_csv', type=str, default='/root/autodl-tmp/labels/labels/unmerge/train')
    parser.add_argument('--path_to_test_csv', type=str, default='/root/autodl-tmp/labels/labels/unmerge/test')
    parser.add_argument('--experiment_dir_name', type=str, default='.')
    parser.add_argument('--num_epoch', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--gpu_id', type=str, default='0')
    parser.add_argument('--clip_model_name', type=str, default='/root/clip_model')
    parser.add_argument('--vit_model_name', type=str, default='/root/vit-base-patch16-384')
    parser.add_argument('--temperature', type=float, default=4.0)
    parser.add_argument('--vit_lr', type=float, default=1e-5)
    parser.add_argument('--rgb_lr', type=float, default=1e-5)
    parser.add_argument('--head_lr', type=float, default=1e-5)
    parser.add_argument('--attention_lr', type=float, default=1e-5)
    parser.add_argument('--ema_decay', type=float, default=0.999)
    parser.add_argument('--freeze_vit_layers', type=int, default=0)
    parser.add_argument('--freeze_clip_layers', type=int, default=0)
    parser.add_argument('--dataset_type', type=str, default='tad', choices=['tad', 'ava'])
    parser.add_argument('--ava_csv', type=str, default='/root/autodl-tmp/AVA_Files/AVA.txt')
    parser.add_argument('--ava_images', type=str, default='/root/autodl-tmp/images')
    parser.add_argument('--pretrained_model', type=str, default=None)
    parser.add_argument('--num_bins', type=int, default=10, help='CDF分箱数（对应1-10分）')
    parser.add_argument('--emd_p', type=int, default=1, help='EMD损失的p范数（默认L1）')
    return parser.parse_args()

opt = init_args()
os.environ['CUDA_VISIBLE_DEVICES'] = opt.gpu_id
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


big_categories = ["plant", "animal", "artifact", "color", "human", "landscape", "other"]
small_themes = [
    "flower","tree","bird","cat","dog","art","bridge","car","city","food","garden","house","music","street",
    "black","blue","green","grey","orange","pink","white","yellow","family","holiday","people","portrait",
    "water","sunset","sun","snow","sky","sea","scene","river","park","nature","lake","clouds","citysky",
    "beach","light","macro","moon","night","old","summer","winter"
]
aesthetic_prompts = ["high aesthetic quality", "low aesthetic quality"]

big_prompt_templates = {
    "plant": "This image depicts plants, vegetation, or botanical elements",
    "animal": "This image shows animals, wildlife, or creatures",
    "artifact": "This image features man-made objects, structures, or artifacts",
    "color": "This image emphasizes colors, hues, or chromatic themes",
    "human": "This image portrays humans, people, or social interactions",
    "landscape": "This image captures landscapes, scenery, or natural vistas",
    "other": "This image features miscellaneous subjects such as seasonal scenes, old and rusty objects, macro photography"
}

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

ava_semantic_tags = [
    "animal", "architecture", "black_and_white", "candid", "cityscape", "close_up", "clouds", "conceptual",
    "documentary", "fashion", "floral", "food", "geometric_composition", "graffiti", "hdr", "humorous",
    "industrial", "landscape", "macro", "minimalism", "monochrome", "nature", "night", "nudes", "old",
    "panoramic", "people", "performance", "plants", "portrait", "rain", "reflection", "rural", "scenic",
    "seascape", "self_portrait", "silhouette", "sky", "snow", "sports", "still_life", "street", "sunrise_sunset",
    "surreal", "texture", "transportation", "travel", "underwater", "urban", "vintage", "water", "weather",
    "wedding", "wildlife", "winter", "abstract", "autumn", "beach", "birds", "bokeh", "bridge", "cars",
    "castle", "cats", "dogs", "fireworks", "fog", "insects"
]
ava_style_tags = [
    "complementary_colors", "duotones", "hdr", "image_manipulation", "light_on_white", "long_exposure",
    "macro", "minimalism", "motion_blur", "negative_image", "rule_of_thirds", "silhouettes", "soft_focus",
    "vanishing_point"
]

ava_prompt_templates = {
    "animal": "This image features animals, wildlife, or creatures",
    "architecture": "This image depicts buildings, structures, or architectural elements",
    "black_and_white": "This image is in black and white, emphasizing tones and contrast",
    "candid": "This image captures candid moments, spontaneous expressions, or unposed scenes",
    "cityscape": "This image shows cityscapes, urban views, or skylines",
    "close_up": "This image uses close-up shots, focusing on details or subjects",
    "clouds": "This image features clouds, sky formations, or atmospheric effects",
    "conceptual": "This image conveys conceptual ideas, abstract thoughts, or symbolic representations",
    "documentary": "This image documents real-life events, people, or places in a journalistic style",
    "fashion": "This image showcases fashion, clothing, or style trends",
    "floral": "This image features flowers, blossoms, or floral elements",
    "food": "This image depicts food, cuisine, or edible items",
    "geometric_composition": "This image uses geometric shapes and patterns for composition",
    "graffiti": "This image captures graffiti, street art, or urban murals",
    "hdr": "This image applies high dynamic range techniques for enhanced detail",
    "humorous": "This image conveys humor, funny situations, or witty elements",
    "industrial": "This image shows industrial scenes, machinery, or factories",
    "landscape": "This image captures landscapes, natural vistas, or scenery",
    "macro": "This image uses macro photography for close-up details",
    "minimalism": "This image embraces minimalism with simple compositions",
    "monochrome": "This image is monochromatic, using shades of one color",
    "nature": "This image depicts natural elements, wilderness, or outdoors",
    "night": "This image captures nighttime scenes or low-light conditions",
    "nudes": "This image features artistic nudes or human forms",
    "old": "This image shows old, antique, or vintage objects",
    "panoramic": "This image is panoramic, capturing wide views",
    "people": "This image portrays people, crowds, or social interactions",
    "performance": "This image captures performances, shows, or events",
    "plants": "This image depicts plants, vegetation, or botanical elements",
    "portrait": "This image features portraits or close-ups of individuals",
    "rain": "This image shows rain, wet conditions, or stormy weather",
    "reflection": "This image uses reflections in water or surfaces",
    "rural": "This image captures rural scenes, countryside, or farms",
    "scenic": "This image depicts scenic views or beautiful landscapes",
    "seascape": "This image shows seascapes, oceans, or marine views",
    "self_portrait": "This image is a self-portrait of the photographer",
    "silhouette": "This image features silhouettes against bright backgrounds",
    "sky": "This image portrays skies, clouds, or atmospheric views",
    "snow": "This image shows snow, winter landscapes, or frozen scenes",
    "sports": "This image captures sports, action, or athletic events",
    "still_life": "This image features still life arrangements of objects",
    "street": "This image captures streets, urban pathways, or city life",
    "sunrise_sunset": "This image depicts sunrises or sunsets",
    "surreal": "This image conveys surreal or dream-like scenes",
    "texture": "This image emphasizes textures, patterns, or surfaces",
    "transportation": "This image shows vehicles, roads, or transport systems",
    "travel": "This image relates to travel, journeys, or destinations",
    "underwater": "This image captures underwater scenes or marine life",
    "urban": "This image depicts urban environments or city life",
    "vintage": "This image has a vintage or retro style",
    "water": "This image features water bodies, rivers, or aquatic elements",
    "weather": "This image shows weather conditions or phenomena",
    "wedding": "This image captures weddings, ceremonies, or celebrations",
    "wildlife": "This image features wildlife, animals in nature",
    "winter": "This image depicts winter scenes or cold weather",
    "abstract": "This image is abstract, non-representational art",
    "autumn": "This image captures autumn scenes or fall colors",
    "beach": "This image shows beaches, shores, or coastal areas",
    "birds": "This image features birds or avian species",
    "bokeh": "This image uses bokeh effects for blurred backgrounds",
    "bridge": "This image depicts bridges or crossings",
    "cars": "This image shows cars, vehicles, or automobiles",
    "castle": "This image features castles or historic buildings",
    "cats": "This image portrays cats or felines",
    "dogs": "This image shows dogs or canines",
    "fireworks": "This image captures fireworks or explosions",
    "fog": "This image features fog or misty conditions",
    "insects": "This image depicts insects or bugs",
    "complementary_colors": "This image uses complementary colors for visual contrast and harmony",
    "duotones": "This image employs duotone effects, using two colors for artistic expressions",
    "hdr": "This image uses high dynamic range techniques for enhanced contrast and detail",
    "image_manipulation": "This image involves image manipulation or digital editing",
    "light_on_white": "This image features light on white, high-key lighting",
    "long_exposure": "This image uses long exposure to capture motion or light trails",
    "macro": "This image uses macro photography, close-up details, or micro views",
    "minimalism": "This image embraces minimalism, simplicity, and negative space",
    "motion_blur": "This image incorporates motion blur to convey speed or movement",
    "negative_image": "This image uses negative effects, inverting colors for dramatic impact",
    "rule_of_thirds": "This image follows the rule of thirds for balanced composition",
    "silhouettes": "This image features silhouettes against bright backgrounds",
    "soft_focus": "This image employs soft focus for dreamy or ethereal effects",
    "vanishing_point": "This image uses vanishing points to create depth and perspective"
}

def generate_clip_prompts(dataset_type='tad'):
    prompts = [big_prompt_templates[k] for k in big_categories]
    prompts += [small_prompt_templates[k] for k in small_themes]
    if dataset_type == 'ava':
        prompts += [ava_prompt_templates[k] for k in ava_semantic_tags + ava_style_tags]
    prompts += aesthetic_prompts
    return prompts


class CustomDataset(Dataset):
    def __init__(self, csv_dir, img_dir, if_train=True, dataset_type='tad'):
        self.img_dir = img_dir
        self.if_train = if_train
        self.dataset_type = dataset_type
        
        self.vit_transform = transforms.Compose([
            transforms.RandomResizedCrop(384, scale=(0.8, 1.0)) if if_train else transforms.Resize((384, 384)),
            transforms.RandomHorizontalFlip() if if_train else transforms.Lambda(lambda x: x),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        self.raw_transform = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor()
        ])
        
        self.data = []
        if self.dataset_type == 'tad':
            all_themes = big_categories + small_themes + ["high_aesthetic", "low_aesthetic"]
            for theme in all_themes:
                csv_path = os.path.join(csv_dir, f"{theme}.csv")
                if not os.path.exists(csv_path): continue
                df = pd.read_csv(csv_path)
                if 'image' not in df.columns or 'score' not in df.columns: continue
                df = df[df['score'].apply(lambda x: isinstance(x, (int, float)) and not pd.isna(x) and not np.isinf(x))]
                if df.empty: continue
                df = df[['image', 'score']].copy()
                self.data.append(df)
            self.data = pd.concat(self.data, ignore_index=True)
        elif self.dataset_type == 'ava':
            df = pd.read_csv(csv_dir, header=None, delim_whitespace=True)
            image_id = df.iloc[:, 1]
            votes = df.iloc[:, 2:12]
            score_sum = (votes * np.arange(1, 11)).sum(axis=1)
            vote_count = votes.sum(axis=1).replace(0, 1)
            score = score_sum / vote_count
            df_new = pd.DataFrame({'image': image_id.astype(str) + '.jpg', 'score': score})
            min_score = df_new['score'].min()
            max_score = df_new['score'].max()
            df_new['score'] = 1 + 9 * (df_new['score'] - min_score) / (max_score - min_score + 1e-8)
            print("AVA scores normalized using min-max scaling to [1, 10]")
            train_df, test_df = train_test_split(df_new, test_size=0.2, random_state=42)
            self.data = train_df if if_train else test_df
        print(f"Loaded {len(self.data)} samples from {csv_dir}")

    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_path = os.path.join(self.img_dir, row['image'])
        try:
            img = default_loader(img_path)
            vit_img = self.vit_transform(img)
            raw_img = self.raw_transform(img)
            score = float(row['score'])
            return vit_img, raw_img, score
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return torch.zeros(3, 384, 384), torch.zeros(3, 512, 512), 5.0

def custom_collate_fn(batch):
    vit_imgs, raw_imgs, scores = zip(*batch)
    return torch.stack(vit_imgs), torch.stack(raw_imgs), torch.tensor(scores, dtype=torch.float32)


def rgb2hsv_torch(rgb):
    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    mx = torch.max(rgb, dim=1)[0]
    mn = torch.min(rgb, dim=1)[0]
    df = mx - mn
    h = torch.zeros_like(mx)
    s = torch.zeros_like(mx)
    v = mx
    mask_df = df > 0
    mask_r = (r == mx) & mask_df
    h[mask_r] = (60 * (g - b)[mask_r] / df[mask_r] + 360) % 360
    mask_g = (g == mx) & mask_df
    h[mask_g] = (60 * (b - r)[mask_g] / df[mask_g] + 120) % 360
    mask_b = (b == mx) & mask_df
    h[mask_b] = (60 * (r - g)[mask_b] / df[mask_b] + 240) % 360
    h = h / 360.0
    s = torch.where(mx > 0, df / mx, s)
    return torch.stack([h, s, v], dim=1)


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


class CrossModalAttention(nn.Module):
    def __init__(self, modal_dims, hidden_dim=256, num_heads=4):
        super().__init__()
        self.modal_num = len(modal_dims)
        self.hidden_dim = hidden_dim
        self.proj_layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU()
            ) for in_dim in modal_dims
        ])
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            batch_first=True
        )
        self.output_layer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU()
        )
    
    def forward(self, modal_features):
        proj_feats = []
        for feat, proj in zip(modal_features, self.proj_layers):
            if len(feat.shape) == 1:
                feat = feat.unsqueeze(1)
            proj_feat = proj(feat)
            proj_feats.append(proj_feat)
        attn_input = torch.stack(proj_feats, dim=1)
        attn_output, attn_weights = self.attn(attn_input, attn_input, attn_input)
        modal_weights = F.softmax(attn_weights.mean(dim=1), dim=1)
        fused_feat = (attn_output * modal_weights.unsqueeze(-1)).sum(dim=1)
        fused_feat = self.output_layer(fused_feat)
        return fused_feat, modal_weights


class RGBEvaluator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            SiLU()
        )
        
        self.ds_block = DepthwiseSeparableConv(
            in_ch=64, out_ch=96, kernel_size=3, stride=1, padding=1
        )
        
        self.gap = nn.AdaptiveAvgPool2d(1)
        
        self.fc = nn.Linear(96, 10)

    def forward(self, x):
        x = self.conv_block(x)
        x = self.ds_block(x)
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        cdf_logits = self.fc(x)
        return cdf_logits


class CLIPThemeExtractor(nn.Module):
    def __init__(self, model_name_or_path, dataset_type='tad'):
        super().__init__()
        print(f"Loading CLIP model from: {model_name_or_path}")
        self.clip = CLIPModel.from_pretrained(model_name_or_path)
        self.clip_image_size = self.clip.config.vision_config.image_size
        print(f"CLIP vision config: hidden_size={self.clip.config.vision_config.hidden_size}, "
              f"input_size={self.clip_image_size}x{self.clip_image_size}")

        processor = CLIPProcessor.from_pretrained(model_name_or_path, use_fast=True)
        clip_prompts = generate_clip_prompts(dataset_type)
        device = next(self.clip.parameters()).device

        with torch.no_grad(), torch.cuda.amp.autocast(enabled=False):
            inputs = processor(text=clip_prompts, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            text_embeds = self.clip.get_text_features(**inputs)
            text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)

        self.register_buffer('text_embeds', text_embeds)
        self.register_buffer('logit_scale', self.clip.logit_scale.exp().unsqueeze(0))

        for p in self.clip.text_model.parameters():
            p.requires_grad = False
        total_layers = len(self.clip.vision_model.encoder.layers)
        for i, layer in enumerate(self.clip.vision_model.encoder.layers):
            requires_grad = (i >= total_layers - 2)
            for p in layer.parameters():
                p.requires_grad = requires_grad

    def forward(self, pixel_values):
        with torch.cuda.amp.autocast(enabled=False):
            image_embeds = self.clip.get_image_features(pixel_values=pixel_values)
            image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)

        text_embeds = self.text_embeds.to(image_embeds.device)
        logits = image_embeds @ text_embeds.T * self.logit_scale.to(image_embeds.device)

        return {
            'clip_logits': logits,
            'clip_image_embeds': image_embeds
        }


class APN(nn.Module):
    def __init__(self, clip_model_name_or_path, vit_model_name, dataset_type='tad'):
        super().__init__()
        self.vit = ViTModel.from_pretrained(
            vit_model_name,
            local_files_only=True,
            from_tf=False,
            load_in_8bit=False,
            ignore_mismatched_sizes=True
        )
        self.vit_config = self.vit.config
        self.image_size = self.vit_config.image_size
        self.patch_size = self.vit_config.patch_size
        self.num_patches = (self.image_size // self.patch_size) ** 2
        self.patch_h = self.patch_w = int(np.sqrt(self.num_patches))
        self.hidden_size = self.vit_config.hidden_size
        
        self.spatial_attn = SpatialAttention(kernel_size=7)
        self.clip_theme = CLIPThemeExtractor(clip_model_name_or_path, dataset_type=dataset_type)
        self.rgb = RGBEvaluator()
        
        self.NUM_PROMPTS = len(generate_clip_prompts(dataset_type))
        modal_dims = [self.hidden_size, 10, self.NUM_PROMPTS]
        self.cross_modal_attn = CrossModalAttention(
            modal_dims=modal_dims,
            hidden_dim=256,
            num_heads=4
        )
        
        self.head = nn.Sequential(
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, 10)
        )
        
        total_vit_layers = len(self.vit.encoder.layer)
        for i, layer in enumerate(self.vit.encoder.layer):
            if i < total_vit_layers - 4:
                for p in layer.parameters():
                    p.requires_grad = False

    def forward(self, vit_pixel_values, raw_images, clip_pixel_values):
        vit_outputs = self.vit(pixel_values=vit_pixel_values)
        patch_feats = vit_outputs.last_hidden_state[:, 1:, :]
        patch_feat_map = patch_feats.permute(0, 2, 1).view(
            -1, self.hidden_size, self.patch_h, self.patch_w
        )
        attn_feat_map, attn_map = self.spatial_attn(patch_feat_map)
        vit_feat = torch.mean(attn_feat_map, dim=(2, 3))
        
        with torch.no_grad():
            clip_logits = self.clip_theme(clip_pixel_values)['clip_logits']
        theme_weights = F.softmax(clip_logits, dim=1)
        
        rgb_cdf_logits = self.rgb(raw_images)
        
        modal_features = [vit_feat, rgb_cdf_logits, theme_weights]
        fused_feat, modal_weights = self.cross_modal_attn(modal_features)
        
        final_cdf_logits = self.head(fused_feat)
        
        if self.training:
            return clip_logits, final_cdf_logits, attn_map, modal_weights
        else:
            return clip_logits, final_cdf_logits


def cumulative_distribution(scores, num_bins=10):
    device = scores.device
    bin_edges = torch.linspace(1.0, 11.0, num_bins + 1, device=device)
    bin_idx = torch.bucketize(scores, bin_edges[:-1])
    bin_idx = torch.clamp(bin_idx, 0, num_bins - 1)
    arange = torch.arange(num_bins, device=device)
    true_cdf = (arange < bin_idx.unsqueeze(1)).float()
    return true_cdf

def emd_loss(pred_cdf, true_cdf, p=1):
    diff = pred_cdf - true_cdf
    if p == 1:
        return diff.abs().mean()
    else:
        return (diff ** p).mean()

def total_loss(student_logits, pred_cdf_logits, teacher_logits, true_score, T, num_bins=10, emd_p=1):
    student_soft = F.log_softmax(student_logits / T, dim=1)
    teacher_soft = F.softmax(teacher_logits / T, dim=1)
    kl_loss = T**2 * F.kl_div(student_soft, teacher_soft, reduction='batchmean')
    
    pred_prob_incr = torch.sigmoid(pred_cdf_logits)
    pred_cdf = torch.cumsum(pred_prob_incr, dim=1)
    pred_cdf = pred_cdf / pred_cdf[:, -1].unsqueeze(1)
    
    true_cdf = cumulative_distribution(true_score, num_bins)
    
    emd = emd_loss(pred_cdf, true_cdf, p=emd_p)
    
    return 0.3 * kl_loss + 0.7 * emd


class AverageMeter:
    def __init__(self): self.reset()
    def reset(self): self.val = self.avg = self.sum = self.count = 0
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def safe_corrcoef(preds, labels):
    preds = np.array(preds, dtype=np.float64)
    labels = np.array(labels, dtype=np.float64)
    mask = np.isfinite(preds) & np.isfinite(labels)
    preds, labels = preds[mask], labels[mask]
    if len(preds) < 2 or np.std(preds) == 0 or np.std(labels) == 0:
        return 0.0, 0.0
    return pearsonr(preds, labels)[0], spearmanr(preds, labels)[0]

def get_pred_score_from_cdf(pred_cdf_logits):
    pred_prob_incr = torch.sigmoid(pred_cdf_logits)
    pred_cdf = torch.cumsum(pred_prob_incr, dim=1)
    pred_cdf = pred_cdf / pred_cdf[:, -1].unsqueeze(1)
    bin_centers = torch.linspace(1.5, 10.5, 10, device=pred_cdf_logits.device)
    pred_score = (pred_prob_incr * bin_centers.unsqueeze(0)).sum(dim=1)
    return pred_score.clamp(1.0, 10.0)


def train_one_epoch(params, model, loader, clip_processor, optimizer, scheduler, scaler, ema, writer, epoch):
    model.train()
    losses = AverageMeter()
    T = params['temperature']
    vit_weight_avg = AverageMeter()
    rgb_weight_avg = AverageMeter()
    clip_weight_avg = AverageMeter()
    
    for vit_imgs, raw_imgs, scores in tqdm(loader, desc=f"Train {epoch}", leave=False):
        vit_imgs = vit_imgs.to(device, non_blocking=True)
        raw_imgs = raw_imgs.to(device, non_blocking=True)
        scores = scores.to(device, non_blocking=True)
        
        clip_inputs = clip_processor(images=raw_imgs, return_tensors="pt", padding=True)
        clip_inputs = {k: v.to(device, non_blocking=True) for k, v in clip_inputs.items()}
        
        with torch.no_grad():
            teacher_logits = model.clip_theme(clip_inputs['pixel_values'])['clip_logits']
        
        with torch.cuda.amp.autocast():
            student_logits, pred_cdf_logits, _, modal_weights = model(
                vit_imgs, raw_imgs, clip_inputs['pixel_values']
            )
            loss = total_loss(
                student_logits, pred_cdf_logits, teacher_logits, scores, T,
                num_bins=params['num_bins'], emd_p=params['emd_p']
            )
        
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        if ema:
            ema.update()
        
        losses.update(loss.item(), vit_imgs.size(0))
        vit_weight_avg.update(modal_weights[:, 0].mean().item(), vit_imgs.size(0))
        rgb_weight_avg.update(modal_weights[:, 1].mean().item(), vit_imgs.size(0))
        clip_weight_avg.update(modal_weights[:, 2].mean().item(), vit_imgs.size(0))
    
    writer.add_scalar('Train/ViT_Weight', vit_weight_avg.avg, epoch)
    writer.add_scalar('Train/RGB_Weight', rgb_weight_avg.avg, epoch)
    writer.add_scalar('Train/CLIP_Weight', clip_weight_avg.avg, epoch)
    writer.add_scalar('Train/Loss', losses.avg, epoch)
    writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

def validate(params, model, loader, clip_processor, ema, writer, epoch):
    if ema:
        ema.apply_shadow()
    model.eval()
    losses = AverageMeter()
    preds, trues = [], []
    T = params['temperature']
    
    with torch.no_grad():
        for vit_imgs, raw_imgs, scores in tqdm(loader, desc=f"Val {epoch}", leave=False):
            vit_imgs = vit_imgs.to(device, non_blocking=True)
            raw_imgs = raw_imgs.to(device, non_blocking=True)
            scores = scores.to(device, non_blocking=True)
            
            clip_inputs = clip_processor(images=raw_imgs, return_tensors="pt", padding=True)
            clip_inputs = {k: v.to(device, non_blocking=True) for k, v in clip_inputs.items()}
            
            teacher_logits = model.clip_theme(clip_inputs['pixel_values'])['clip_logits']
            student_logits, pred_cdf_logits = model(vit_imgs, raw_imgs, clip_inputs['pixel_values'])
            
            loss = total_loss(
                student_logits, pred_cdf_logits, teacher_logits, scores, T,
                num_bins=params['num_bins'], emd_p=params['emd_p']
            )
            losses.update(loss.item(), vit_imgs.size(0))
            
            pred_score = get_pred_score_from_cdf(pred_cdf_logits)
            preds.append(pred_score.cpu().numpy().flatten())
            trues.append(scores.cpu().numpy().flatten())
    
    if ema:
        ema.restore()
    
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    lcc, srcc = safe_corrcoef(preds, trues)
    
    writer.add_scalar('Val/SRCC', srcc, epoch)
    writer.add_scalar('Val/LCC', lcc, epoch)
    writer.add_scalar('Val/Loss', losses.avg, epoch)
    if len(pred_cdf_logits) > 0:
        sample_pred_cdf = torch.sigmoid(pred_cdf_logits[0]).cpu().numpy()
        writer.add_histogram('Val/Sample_Pred_CDF', sample_pred_cdf, epoch)
    
    try:
        nni.report_intermediate_result({'default': srcc, 'lcc': lcc})
    except: pass
    
    return losses.avg, lcc, srcc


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
   
    is_complete, (has_config, has_preprocessor, has_weight) = is_complete_dir(base_dir)
    if is_complete:
        print(f" ✅ 当前目录已是完整模型目录！")
        return base_dir
   
    print(f" ⚠️ 当前目录不完整（配置：{has_config}，预处理：{has_preprocessor}，权重：{has_weight}）")
    print(f" 开始搜索一级子目录...")
    subdirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    if not subdirs:
        raise FileNotFoundError(f"❌ {base_dir} 下没有子目录，且当前目录不完整")
   
    for subdir in subdirs:
        subdir_path = os.path.join(base_dir, subdir)
        is_sub_complete, _ = is_complete_dir(subdir_path)
        if is_sub_complete:
            print(f" ✅ 在一级子目录中找到完整模型目录：{subdir_path}")
            return subdir_path
   
    raise FileNotFoundError(
        f"\n❌ 未找到完整的模型目录！\n"
        f"当前检查路径：{base_dir}（及所有一级子目录）"
    )


def start_train(params):
    clip_path = params['clip_model_name']
    print(f"\n=== 初始化CLIP模型路径 ===")
    print(f"用户指定路径：{clip_path}")
    if os.path.isdir(clip_path):
        clip_path = find_model_dir(clip_path)
    clip_processor = CLIPProcessor.from_pretrained(clip_path, use_fast=True)
    
    vit_path = params['vit_model_name']
    print(f"\n=== 初始化ViT模型路径 ===")
    print(f"用户指定路径：{vit_path}")
    if os.path.isdir(vit_path):
        vit_path = find_model_dir(vit_path)
    ViTImageProcessor.from_pretrained(vit_path)
    
    if params['dataset_type'] == 'ava':
        train_ds = CustomDataset(params['ava_csv'], params['ava_images'], if_train=True, dataset_type='ava')
        test_ds = CustomDataset(params['ava_csv'], params['ava_images'], if_train=False, dataset_type='ava')
    else:
        train_ds = CustomDataset(params['path_to_train_csv'], params['path_to_images'], if_train=True, dataset_type='tad')
        test_ds = CustomDataset(params['path_to_test_csv'], params['path_to_images'], if_train=False, dataset_type='tad')
    
    train_loader = DataLoader(train_ds, batch_size=params['batch_size'], shuffle=True,
                              num_workers=params['num_workers'], collate_fn=custom_collate_fn,
                              pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_ds, batch_size=params['batch_size'], shuffle=False,
                             num_workers=params['num_workers'], collate_fn=custom_collate_fn,
                             pin_memory=True, persistent_workers=True)
    
    model = APN(clip_path, vit_path, params['dataset_type']).to(device)
    if params['pretrained_model'] and os.path.exists(params['pretrained_model']):
        model.load_state_dict(torch.load(params['pretrained_model'], map_location=device), strict=False)
        print(f"Loaded pretrained model from: {params['pretrained_model']}")
    
    optimizer = optim.Adam([
        {'params': model.vit.parameters(), 'lr': params['vit_lr']},
        {'params': model.spatial_attn.parameters(), 'lr': params['attention_lr']},
        {'params': model.rgb.parameters(), 'lr': params['rgb_lr']},
        {'params': model.cross_modal_attn.parameters(), 'lr': params['attention_lr']},
        {'params': model.head.parameters(), 'lr': params['head_lr']},
        {'params': [p for n, p in model.clip_theme.clip.vision_model.named_parameters() if p.requires_grad],
         'lr': params['vit_lr'] * 0.1}
    ])
    total_steps = len(train_loader) * params['num_epoch']
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler()
    ema = EMA(model, decay=params['ema_decay']) if params['ema_decay'] > 0 else None
    
    writer = SummaryWriter(os.path.join(params['experiment_dir_name'], 'logs'))
    best_srcc = -1
    for epoch in range(params['num_epoch']):
        train_one_epoch(params, model, train_loader, clip_processor,
                       optimizer, scheduler, scaler, ema, writer, epoch)
        _, lcc, srcc = validate(params, model, test_loader, clip_processor,
                              ema, writer, epoch)
        if srcc > best_srcc:
            best_srcc = srcc
            model_save_path = os.path.join(params['experiment_dir_name'], f"best_model_srcc{srcc:.4f}.pth")
            torch.save(model.state_dict(), model_save_path)
            print(f"Best model saved to: {model_save_path}")
    
    try:
        nni.report_final_result({'default': best_srcc})
    except:
        pass
    writer.close()
    print(f"训练完成，最佳SRCC: {best_srcc:.4f}")


if __name__ == "__main__":
    try:
        tuner_params = nni.get_next_parameter()
        if not isinstance(tuner_params, dict):
            tuner_params = dict(tuner_params)
    except Exception:
        tuner_params = {}
    params = merge_parameter(vars(opt), tuner_params)
    os.makedirs(params['experiment_dir_name'], exist_ok=True)
    start_train(params)