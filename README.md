# [融合高斯映射与自适应前馈的轻量医学图像分割](https://www.aas.net.cn/cn/article/doi/10.16383/j.aas.c260191?viewType=HTML)

<p align="center">
  <a href="https://github.com/Strivy-ZSY/litesegformer3d"><img alt="stars" src="https://img.shields.io/github/stars/Strivy-ZSY/litesegformer3d?style=social"></a>
  <a href="https://github.com/Strivy-ZSY/litesegformer3d/blob/main/LICENSE"><img alt="license" src="https://img.shields.io/github/license/Strivy-ZSY/litesegformer3d?color=orange"></a>
  <a href="https://github.com/Strivy-ZSY/litesegformer3d"><img alt="repo size" src="https://img.shields.io/github/repo-size/Strivy-ZSY/litesegformer3d"></a>
  <a href="https://github.com/Strivy-ZSY/litesegformer3d/issues"><img alt="issues" src="https://img.shields.io/github/issues/Strivy-ZSY/litesegformer3d"></a>
</p>

If you would like to view the English version, click [here](README_EN.md)

## 1. 概述
<img src="./img/LiteSegFormer3D.png" />

我们基于SegFormer3D设计了轻量高效的医学图像分割网络**LiteSegFormer3D**。编码器采用Lite KANformer块，以自适应高斯径向基核轻量化注意力（AGBLA）降低参数并增强非线性拟合，配合自适应归一化前馈网络（ANSFFN）校准小批次特征分布；浅层跳跃连接引入3D非对称定向卷积（ADCNet3D）补偿边缘细节，并结合金字塔式深度监督加速收敛。在BraTS 2017、ACDC和Synapse三个数据集上，可训练参数仅1.73M、较基线缩减61.64%，分割精度均优于基线。

## 2. 安装
```cmd
git clone https://github.com/Strivy-ZSY/litesegformer3d.git
cd litesegformer3d
```
### 2.1 环境要求
1.本代码是在cuda 11.8和python 3.8.20环境中运行的。
```cmd
conda create --name lsf3d python=3.8
conda activate lsf3d
```

2.pytorch 安装（cuda 11.8兼容11.3，故可以正常安装）：
```cmd
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

3.其他依赖：
```cmd
pip install -r requirements.txt
```

## 3. 数据集
我们使用的数据分别是[BraTS](https://www.med.upenn.edu/sbia/brats2017/data.html)、[Synapse](https://www.synapse.org/#!Synapse:syn3193805/wiki/217789)和[ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html)
您可以参照[nnUNet](https://github.com/MIC-DKFZ/nnUNet)中数据的预处理方式

将您预处理好的数据存放在`litesegformer3d`文件夹下，以`BraTS`数据集为例，文件夹结构划分如下：
```
./DATASET_Tumor/
  ├── litesegformer3d_raw/
      ├── litesegformer3d_raw_data/
           ├── Task03_tumor/
              ├── imagesTr/
              ├── imagesTs/
              ├── labelsTr/
              ├── labelsTs/
              ├── dataset.json
           ├── Task003_tumor
       ├── litesegformer3d_cropped_data/
           ├── Task003_tumor
```

## 4. 训练

运行`run_scripts`文件夹下的脚本即可，在后续推理中，您只需注释掉脚本中的`train`命令，启用`inference`命令即可。
训练得到的结果会存储在`litesegformer3d`文件夹下的`output_xxx`文件夹中。

## 5. 评估

**2026-12-01 :** 已公开权重文件：[Google Drive](https://drive.google.com/file/d/1fKNzfxYqM_IKt3BGKuwLIvVtYGabfLx9/view?usp=sharing)，欢迎复现与验证🎉

`lsf3d/inferencedata`文件夹下是我们的评估结果和对应的推理得到的测试集结果，如果您想自行推理得到对应的测试结果，请修改`lsf3d`文件夹下的`inference_xxx.py`的测试路径为您的推理测试集存放路径。
评估代码运行的指令您可以查看[inference.txt](https://github.com/Strivy-ZSY/litesegformer3d/blob/main/lsf3d/inferencedata/inference.txt)文件。

### 5.1 BraTS 2017
BraTS 2017是大脑脑瘤MRI数据集，其包含四种模态
<p align="center">
  <div style="position: relative; display: inline-block;">
    <img src="./img/BraTS.png" alt="Wide Image" width="400" style="display: block;">
    <img src="./img/brats_label.png" alt="Narrow Image" width="400" style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);">
  </div>
</p>

### 5.2 ACDC
ACDC是心脏器官分割MRI数据集(此处的`SegFormer3D`的指标是我们实测得到的)
<p align="center">
  <div style="position: relative; display: inline-block;">
    <img src="./img/ACDC.png" alt="Wide Image" width="400" style="display: block;">
    <img src="./img/acdc_label.png" alt="Narrow Image" width="400" style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);">
  </div>
</p>

### 5.3 Synapse
Synapse是腹部多器官分割CT数据集
<p align="center">
  <div style="position: relative; display: inline-block;">
    <img src="./img/Synapse.png" alt="Wide Image" width="400" style="display: block;">
    <img src="./img/synapse_label.png" alt="Narrow Image" width="400" style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);">
  </div>
</p>

## 6. 致谢

我们的实现基于[PyTorch](https://github.com/pytorch/pytorch)框架，数据集预处理参考了[nnUNet](https://github.com/MIC-DKFZ/nnUNet)的工作，代码构建参考了[nnUNet](https://github.com/MIC-DKFZ/nnUNet)、[FastKAN](https://github.com/ZiyaoLi/fast-kan)、[ACNet](https://github.com/DingXiaoH/ACNet)和[Mona](https://github.com/LeiyiHU/mona)的工作，基线模型实现参考了[SegFormer3D](https://github.com/OSUPCVLab/SegFormer3D)的工作。
此外，我们编写Readme文件时参考了[TiM4Rec](https://github.com/AlwaysFHao/TiM4Rec)的工作。
