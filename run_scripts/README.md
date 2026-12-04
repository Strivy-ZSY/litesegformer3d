您在运行`BraTS 2017`数据集**推理**的时候，请将[litesegformer3d_trainer_tumor.py](https://github.com/Strivy-ZSY/litesegformer3d/blob/main/lsf3d/training/network_training/litesegformer3d_trainer_tumor.py)的`splits[self.fold]['val']`的值改为和`nnFormer`中[tumor_dataset.json](https://github.com/282857341/nnFormer/blob/main/nnformer/dataset_json/tumor_dataset.json)统一的数据，用于测试集推理。
具体代码如下：
```py
            splits[self.fold]['val'] = np.array(['BRATS_058', 'BRATS_059', 'BRATS_076', 'BRATS_077', 'BRATS_099', 'BRATS_113', 'BRATS_114', 'BRATS_124', 'BRATS_139', 'BRATS_151', 'BRATS_152', 'BRATS_157', 'BRATS_190', 'BRATS_240', 'BRATS_242', 'BRATS_295', 'BRATS_305', 'BRATS_325', 'BRATS_331', 'BRATS_362', 'BRATS_389', 'BRATS_425, 'BRATS_432', 'BRATS_450'])
```
同理，`ACDC`数据集**推理**的时候，请将[litesegformer3d_trainer_acdc.py](https://github.com/Strivy-ZSY/litesegformer3d/blob/main/lsf3d/training/network_training/litesegformer3d_trainer_acdc.py)的`splits[self.fold]['val']`的值改为和`nnFormer`中[ACDC_dataset.json](https://github.com/282857341/nnFormer/blob/main/nnformer/dataset_json/ACDC_dataset.json)统一的数据，用于测试集推理。
```py
            splits[self.fold]['val'] = np.array(['patient002_frame01', 'patient002_frame12', 'patient003_frame01','patient003_frame15', 'patient008_frame01', 'patient008_frame13', 'patient009_frame01', 'patient009_frame13', 'patient012_frame01', 'patient012_frame13', 'patient014_frame01', 'patient014_frame13', 'patient017_frame01', 'patient017_frame09', 'patient024_frame01', 'patient024_frame09', 'patient042_frame01', 'patient042_frame16', 'patient048_frame01', 'patient048_frame08', 'patient049_frame01', 'patient049_frame11', 'patient053_frame01', 'patient053_frame12', 'patient055_frame01', 'patient055_frame10', 'patient064_frame01', 'patient064_frame12', 'patient067_frame01', 'patient067_frame10', 'patient079_frame01', 'patient079_frame11', 'patient081_frame01', 'patient081_frame07', 'patient088_frame01', 'patient088_frame12', 'patient092_frame01', 'patient092_frame06', 'patient095_frame01', 'patient095_frame12'])
```
`Synapse`数据集样本有限, 因此其在训练划分时, 验证集同时被用做测试集.



When running inference on the `BraTS 2017` dataset, please modify the value of `splits[self.fold]['val']` in [litesegformer3d_trainer_tumor.py](https://github.com/Strivy-ZSY/litesegformer3d/blob/main/lsf3d/training/network_training/litesegformer3d_trainer_tumor.py) to match the data used for testing in `nnFormer`, specifically the entries listed in [tumor_dataset.json](https://github.com/282857341/nnFormer/blob/main/nnformer/dataset_json/tumor_dataset.json).
The specific code should be as follows:
```py
            splits[self.fold]['val'] = np.array(['BRATS_058', 'BRATS_059', 'BRATS_076', 'BRATS_077', 'BRATS_099', 'BRATS_113', 'BRATS_114', 'BRATS_124', 'BRATS_139', 'BRATS_151', 'BRATS_152', 'BRATS_157', 'BRATS_190', 'BRATS_240', 'BRATS_242', 'BRATS_295', 'BRATS_305', 'BRATS_325', 'BRATS_331', 'BRATS_362', 'BRATS_389', 'BRATS_425', 'BRATS_432', 'BRATS_450'])
```
Similarly, when running inference on the `ACDC` dataset, please update the value of `splits[self.fold]['val']` in [litesegformer3d_trainer_acdc.py](https://github.com/Strivy-ZSY/litesegformer3d/blob/main/lsf3d/training/network_training/litesegformer3d_trainer_acdc.py) to align with the data specified in `nnFormer`'s [ACDC_dataset.json](https://github.com/282857341/nnFormer/blob/main/nnformer/dataset_json/ACDC_dataset.json), intended for test set inference.
```py
            splits[self.fold]['val'] = np.array(['patient002_frame01', 'patient002_frame12', 'patient003_frame01','patient003_frame15', 'patient008_frame01', 'patient008_frame13', 'patient009_frame01', 'patient009_frame13', 'patient012_frame01', 'patient012_frame13', 'patient014_frame01', 'patient014_frame13', 'patient017_frame01', 'patient017_frame09', 'patient024_frame01', 'patient024_frame09', 'patient042_frame01', 'patient042_frame16', 'patient048_frame01', 'patient048_frame08', 'patient049_frame01', 'patient049_frame11', 'patient053_frame01', 'patient053_frame12', 'patient055_frame01', 'patient055_frame10', 'patient064_frame01', 'patient064_frame12', 'patient067_frame01', 'patient067_frame10', 'patient079_frame01', 'patient079_frame11', 'patient081_frame01', 'patient081_frame07', 'patient088_frame01', 'patient088_frame12', 'patient092_frame01', 'patient092_frame06', 'patient095_frame01', 'patient095_frame12'])
```
Due to the limited number of samples in the `Synapse` dataset, its validation set is simultaneously used as the test set during training.
