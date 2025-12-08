![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-red)

### I. 项目总览与简介 

1.1**摘要与核心贡献**CLIP-ARNet 是一种新颖的三分支多模态融合网络，旨在全面捕捉图像的高级视觉、低级感知和语义主题先验。通过引入跨模态注意力机制 (CMA)，模型能够对各模态信息进行动态加权和自适应融合，从而有效应对主题依赖的美学评估挑战。我们的训练策略采用两阶段进行：首先，利用大规模的 AVA 数据集进行端到端预训练（解冻所有层），以捕获通用的美学分布信息；随后，在 TAD66K 数据集上进行主题驱动的微调，此时可部分解冻（或冻结底层）以保护预训练特征。目前，CLIP-ARNet 的性能已非常接近 TAD66K 数据集的 SOTA 目标，仅有不到一个百分点的差距。我们期待通过后续的架构与训练优化，实现 SOTA 性能，并同时提供精准美学分数和语义主题预测。

1.2**模型架构可视化** 

![model](picture/model.png)

1.3**我的环境** Ubuntu 22.04.5   RTX 3090 24g *1   库信息请见requirements.txt 

1,4**模型简介** 见model.md

------

### II. 环境配置与安装 

2.1 **环境依赖** Python 版本 3.12

2.2 **安装步骤** 

```ba
### 1.创建conda环境（若不使用conda可忽略）
conda create -n clip_arnet python=3.12 -y
conda activate clip_arnet
### 2.克隆代码仓库
git clone https://github.com/cumt-jk/CLIP-ARNet.git
cd CLIP-ARNet
### 3.装依赖
pip install -r requirements.txt
```



------

### III. 数据集准备 

3.1 **数据下载** 

AVA数据集：https://github.com/imfing/ava_downloader

TAD66K数据集：https://github.com/woshidandan/TANet-image-aesthetics-and-quality-assessment

------

### IV. 模型库与预训练权重 

4.1 **预训练权重下载** 

AVA数据集：ava_best_model_srcc0.7084.pth

TAD66K数据集：tad66k_best_model_srcc0.5021.pth

------

### V. 使用指南

5.1 **训练模型 (Training)**

```ba
### TAD66K数据集
python train_tad.py --gpu_id 0 --batch_size 16 --num_epoch 30 --num_workers 4 --dataset_type tad --path_to_images /root/autodl-tmp/TAD66K --path_to_train_csv /root/autodl-tmp/labels/labels/unmerge/train --path_to_test_csv /root/autodl-tmp/labels/labels/unmerge/test --clip_model_name /root/clip_model --vit_model_name /root/vit-base-patch16-384 --experiment_dir_name ./exp_tad
### AVA数据集
python train_ava.py --gpu_id 0 --dataset_type ava --ava_csv /root/autodl-tmp/AVA_Files/AVA.txt --ava_images /root/autodl-tmp/images --batch_size 16 --num_epoch 30 --num_workers 4 --clip_model_name /root/clip_model --vit_model_name /root/vit-base-patch16-384 --experiment_dir_name ./exp_ava

```

5. 2**单张图片推理演示** 

------

### VI. 实验结果与分析 

6.1 **定量结果 (Quantitative Results)** 

CLIP-ARNet:srcc:0.5021 lcc:0.5243

TANET:srcc:0.513 lcc:0.531

------

### VII. 学术引用与协议 

7. 1**许可证 (License)** ：This project is licensed under the MIT License.

------

### VIII. 附录与致谢

8.1 **优化方向** 

1.通过预训练AVA得到的权重不够好，还有优化空间。

2.在两个数据集上使用的损失函数不同，可以考虑训练AVA数据集时把其EMD损失也换成MSE损失。

3.提示词模版还有待优化。

4.模型架构有待优化，太容易过拟合。

5.调参的工作做的不够。

8.2 **致谢** 

在此，谨向中国矿业大学的祝汉城老师、北京邮电大学的何帅老师表示衷心的感谢，感谢他们在本研究过程中提供的指导和帮助。
