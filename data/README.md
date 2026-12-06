# FER2013 数据准备

实时摄像头演示使用已训练的模型，不需要下载训练数据。只有重新训练或运行独立测试评估时才需要本数据集。

请自行准备 FER2013 的 CSV 版本，并放到：

```text
data/fer2013.csv
```

CSV 必须包含以下三列：

| 列名 | 内容 |
| --- | --- |
| `emotion` | 类别编号 `0` 到 `6` |
| `pixels` | 2304 个以空格分隔的像素值，对应 48×48 灰度图 |
| `Usage` | `Training`、`PublicTest` 或 `PrivateTest` |

类别顺序：`0=Angry`、`1=Disgust`、`2=Fear`、`3=Happy`、`4=Sad`、`5=Surprise`、`6=Neutral`。

该 CSV 约为 301 MB，应存放在本地数据目录。克隆仓库后，需要补充此文件才能训练或评估。

FER2013 的划分和原始文件说明见 [ICML 竞赛数据页](https://www.kaggle.com/competitions/challenges-in-representation-learning-facial-expression-recognition-challenge/data)。
本地副本的 CSV 从 [公开归档镜像](https://huggingface.co/datasets/DerrickUnleashed/FER-2013/tree/main)解出，MD5 与
[Torchvision 源码](https://docs.pytorch.org/vision/stable/_modules/torchvision/datasets/fer2013.html)记录一致。

## MUTFER2024 训练数据

MUTFER2024 v2 于 2025 年发布，官方包有 13,032 张图片，涵盖项目的七类表情。
数据作者为 Rogerant Tshibangu 和 Jules Tapamo，许可为 CC BY 4.0。
[发布页和下载](https://data.mendeley.com/datasets/vxtwysdsjw/2) ·
[数据论文](https://doi.org/10.1016/j.dib.2025.111592)

从官方 ZIP 生成 48×48 灰度人脸、训练候选清单和计数报告。

```sh
python training/prepare_mutfer2024.py /path/to/mutfer2024-v2.zip data/mutfer2024
```

预处理沿用实时端的 1.3 倍裁剪边距，筛除没有唯一有效人脸的图片和像素完全相同的裁剪。
标签 `Angry, Disgusted, Fearful, Happy, Sad, Surprised, Neutral` 对应项目编号 0–6。
实际样本数和筛除原因记录在 `data/mutfer2024/preparation.json`。

官方 ZIP 按类别组织，未提供受试者编号。混合训练将 `train_manifest.csv` 中的
MUTFER2024 样本只用于训练。

## 合并两份数据

```sh
python training/prepare_mixed_fer.py
```

脚本生成 `data/mixed_fer/manifest.csv` 和 `preparation.json`。训练集混合
FER2013 `Training` 和 MUTFER2024，验证集使用 FER2013 `PublicTest`，最终测试
保留完整 FER2013 `PrivateTest`。脚本从训练集移除训练内完全重复的图像，也在训练侧和
验证侧移除与保留划分重叠的图像。完全重复通过灰度像素哈希判定，近重复通过差值哈希
筛查和归一化像素相关性确认，考虑水平翻转及轻微位移。源数据未提供可核验跨划分人物的编号。

V2 用清单的 `train` 训练，在 `val` 选最佳权重。
最终 V1/V2 对比使用同一份 `test`。实验的 `config.json` 按来源和划分记录七类样本数。

## FER2025 扩容实验

FER2025 的发布方报告七类共 1,589,810 张图，许可为 CC BY-NC 4.0。发布页给出
类别和归档格式，逐图来源和参与者分组未随清单提供。
[FER2025 发布页](https://huggingface.co/datasets/imadhavan/FER2025)

`prepare_fer2025_cache.py` 读取七个类别 TAR 中成对的图像与标签，生成压缩前的
48×48 灰度缓存。程序去除像素完全相同的样本，并根据差值哈希和像素相关性剔除
与 FER2013 验证集或测试集高度相似的图片。缓存绑定其保护清单的 SHA256。

```sh
python training/prepare_fer2025_cache.py --archives /path/to/tars --manifest data/mixed_fer/manifest.csv --output data/fer2025_cache
python training/train_v2.py --manifest data/mixed_fer/manifest.csv --train-cache data/fer2025_cache --external-fraction 0.25 --samples-per-epoch 46000 --selection-metric accuracy --target-accuracy 0.8 --run-name external_trial
```

准确率目标作用于验证集。选定候选权重后，再用原 FER2013 `PrivateTest` 计算最终指标。
