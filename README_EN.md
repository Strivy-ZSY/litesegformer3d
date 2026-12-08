# [Lightweight Medical Image Segmentation Incorporating Gaussian Mapping and Adaptive Feedforward](https://www.aas.net.cn/cn/article/doi/10.16383/j.aas.c260191?viewType=HTML)

<p align="center">
  <a href="https://github.com/Strivy-ZSY/litesegformer3d"><img alt="stars" src="https://img.shields.io/github/stars/Strivy-ZSY/litesegformer3d?style=social"></a>
  <a href="https://github.com/Strivy-ZSY/litesegformer3d/blob/main/LICENSE"><img alt="license" src="https://img.shields.io/github/license/Strivy-ZSY/litesegformer3d?color=orange"></a>
  <a href="https://github.com/Strivy-ZSY/litesegformer3d"><img alt="repo size" src="https://img.shields.io/github/repo-size/Strivy-ZSY/litesegformer3d"></a>
  <a href="https://github.com/Strivy-ZSY/litesegformer3d/issues"><img alt="issues" src="https://img.shields.io/github/issues/Strivy-ZSY/litesegformer3d"></a>
</p>

如果您想阅读中文版本，点击[这里](README.md)

## 1. Overview
<img src="./img/LiteSegFormer3D.png" />

We design **LiteSegFormer3D**, a lightweight and efficient medical image segmentation network based on SegFormer3D. The encoder adopts Lite KANformer blocks, in which adaptive Gaussian radial basis kernel lightweight attention (AGBLA) reduces parameters and enhances nonlinear fitting, and an adaptive normalized feedforward network (ANSFFN) calibrates feature distributions under small batch sizes. In the shallow skip connections, 3D asymmetric directional convolution (ADCNet3D) is introduced to compensate for edge details, and pyramid deep supervision is used to accelerate convergence. On BraTS 2017, ACDC, and Synapse, the model has only 1.73M trainable parameters, a 61.64% reduction from the baseline, while achieving higher segmentation accuracy than the baseline.

## 2. Installation

```cmd
git clone https://github.com/Strivy-ZSY/litesegformer3d.git
cd litesegformer3d
```
### 2.1 Environmental Requirements
1.This code runs in an environment with CUDA 11.8 and Python 3.8.20.
```cmd
conda create --name lsf3d python=3.8
conda activate lsf3d
```

2.PyTorch installation (CUDA 11.8 is compatible with 11.3, so it can be installed normally):
```cmd
pip install torch==1.11.0+cu113 torchvision==0.12.0+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

3.Other dependencies:
```cmd
pip install -r requirements.txt
```

## 3. Dataset

The datasets we use are [BraTS](https://www.med.upenn.edu/sbia/brats2017/data.html), [Synapse](https://www.synapse.org/#!Synapse:syn3193805/wiki/217789), and [ACDC](https://www.creatis.insa-lyon.fr/Challenge/acdc/databases.html). You can refer to the data preprocessing method in [nnUNet](https://github.com/MIC-DKFZ/nnUNet).

Save your preprocessed data in the `litesegformer3d` folder. Using the `BraTS` dataset as an example, the folder structure is organized as follows:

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

## 4. Training

Simply run the scripts in the `run_scripts` folder. For subsequent inference tasks, you only need to comment out the `train` command in the script and enable the `inference` command.
The results obtained from training will be stored in the `output_xxx` folder under the `litesegformer3d` directory.

## 5. Evaluation

**2026-12-01:** The weight file has been made public: [Google Drive](https://drive.google.com/file/d/1fKNzfxYqM_IKt3BGKuwLIvVtYGabfLx9/view?usp=sharing). Reproduction and verification are welcome 🎉

The `lsf3d/inferencedata` folder contains our evaluation results and the corresponding inference outcomes for the test set. If you wish to perform your own inference to obtain the test results, please modify the test path in `inference_xxx.py` within the `lsf3d` folder to point to your inference test set storage location. 
To evaluate the code execution instructions, you can refer to the [inference.txt](https://github.com/Strivy-ZSY/litesegformer3d/blob/main/lsf3d/inferencedata/inference.txt) file.


### 5.1 BraTS 2017
BraTS 2017 is a brain tumor MRI dataset, which includes four modalities.
<p align="center">
  <div style="position: relative; display: inline-block;">
    <img src="./img/BraTS.png" alt="Wide Image" width="400" style="display: block;">
    <img src="./img/brats_label.png" alt="Narrow Image" width="400" style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);">
  </div>
</p>

### 5.2 ACDC
ACDC is a cardiac organ segmentation MRI dataset(The metrics of `SegFormer3D` here are obtained from our actual measurements.)
<p align="center">
  <div style="position: relative; display: inline-block;">
    <img src="./img/ACDC.png" alt="Wide Image" width="400" style="display: block;">
    <img src="./img/acdc_label.png" alt="Narrow Image" width="400" style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);">
  </div>
</p>

### 5.3 Synapse
Synapse is a CT dataset for multi-organ segmentation in the abdomen
<p align="center">
  <div style="position: relative; display: inline-block;">
    <img src="./img/Synapse.png" alt="Wide Image" width="400" style="display: block;">
    <img src="./img/synapse_label.png" alt="Narrow Image" width="400" style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);">
  </div>
</p>

## 6. Acknowledgments

Our implementation is based on the [PyTorch](https://github.com/pytorch/pytorch) framework. For dataset preprocessing, we drew inspiration from the work of [nnUNet](https://github.com/MIC-DKFZ/nnUNet). For code construction, we referenced the work of [nnUNet](https://github.com/MIC-DKFZ/nnUNet), [FastKAN](https://github.com/ZiyaoLi/fast-kan), [ACNet](https://github.com/DingXiaoH/ACNet), and [Mona](https://github.com/LeiyiHU/mona). The baseline model implementation was inspired by [SegFormer3D](https://github.com/OSUPCVLab/SegFormer3D). Additionally, we referenced the work of [TiM4Rec](https://github.com/AlwaysFHao/TiM4Rec) when writing the Readme file.
