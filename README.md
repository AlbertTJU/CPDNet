# CPD-Net

[![Paper](https://img.shields.io/badge/Paper-Neurocomputing%202025-blue)](https://doi.org/10.1016/j.neucom.2024.129153)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-1.12%2B-EE4C2C)

Official PyTorch implementation of **Cycle Pixel Difference Network for Crisp Edge Detection** (Neurocomputing, 2025).

CPD-Net is a U-shaped encoder–decoder for edge detection that is trained **from scratch**, without ImageNet-pretrained backbones. It combines a cycle pixel difference convolution (CPDC) with multi-scale context enhancement and a dual-residual decoder to produce thin, crisp edge maps.

<p align="center">
  <img src="assets/teaser.png" alt="CPD-Net edge detection results" width="800"/>
</p>

## ✨ Results

| Dataset | ODS | AC | Params |
|---|---|---|---|
| BSDS500 | 0.813 | 0.352 | 9.75M |
| NYUD-v2 | 0.760 | 0.223 | 9.75M |
| BIPED | 0.898 | 0.426 | 9.75M |
| CID | 0.59 | – | 9.75M |

The model (C=64) runs at about 48 FPS on an NVIDIA A40 with 320×320 inputs. OIS and AP, as well as the S-Eval/C-Eval breakdown, are listed in Tables 4–7 of the paper.

## 📦 Installation

```bash
git clone https://github.com/AlbertTJU/CPDNet.git
cd CPDNet
pip install -r requirements.txt

# sanity check without any data
python tests/smoke_test.py
```

Python 3.8+ and a CUDA-capable GPU are recommended. The code was developed with PyTorch 1.12 / torchvision 0.13, but newer versions should work.

## 🏋️ Training

```bash
# BSDS500 / NYUD-v2 / BIPED
DATA_ROOT=/path/to/data bash scripts/train_bsds500.sh
DATA_ROOT=/path/to/data bash scripts/train_nyud_rgb.sh   # also: train_nyud_hha.sh, train_biped.sh
```

Or call the entry point directly:

```bash
python train.py \
  --dataset bsds500 --data-path /path/to/BSDS500 \
  --epochs 25 --batch-size 8 \
  --crop-size 320 --max-samples 30000 \
  --save-dir runs/cpdnet_bsds500_c64
```

Defaults follow the paper: Adam, learning rate 1e-4, weight decay 5e-4, StepLR (×0.1 every 5 epochs), 320×320 crops and the hybrid focal loss.

Each dataset root contains a text file with one sample per line, `image_path label_path` (test lists may contain the image path only). The paper uses offline augmentation (flips, 15° rotations, random crops); this repository consumes the resulting lists.

## 🔍 Testing

```bash
python test.py \
  --checkpoint runs/cpdnet_bsds500_c64/latest.pt \
  --dataset bsds500 --data-path /path/to/BSDS500 \
  --multi-scale --sliding-window \
  --save-dir runs/eval_bsds500
```

Predictions are written as 8-bit PNG files and MATLAB `.mat` files. ODS/OIS/AP are computed with the standard BSDS boundary benchmark (MATLAB); the Python code only produces the prediction maps.

Other entry points:

```bash
# single image / directory
python tools/predict.py --input path/to/image.jpg --checkpoint model.pt --output runs/predict

# NYUD-v2 RGB + HHA fusion
python tools/test_nyud_rgb_hha.py --data-path /path/to/NYUD \
  --rgb-checkpoint rgb.pt --hha-checkpoint hha.pt

# CID
python tools/test_cid.py --images /path/to/CID/images --checkpoint model.pt

# inference speed
python tools/benchmark_fps.py --checkpoint model.pt --input-size 320 320 --batch-size 16
```

Pretrained weights are not distributed with this repository; train a model or provide your own checkpoint matching the released C=64 architecture.

## 📁 Repository layout

```text
CPDNet/
├── cpnet/     # core package: model, CPDC blocks, loss, datasets, engine
├── tools/     # prediction, CID / NYUD inference, FPS benchmark
├── scripts/   # example training / testing commands
├── tests/     # dataset-free smoke tests
├── train.py
└── test.py
```

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{liu2025cpdnet,
  title   = {Cycle pixel difference network for crisp edge detection},
  author  = {Liu, Changsong and Zhang, Wei and Liu, Yanyan and Li, Mingyang and
             Li, Wenlin and Fan, Yifeng and Bai, Xiangnan and Zhang, Liang},
  journal = {Neurocomputing},
  volume  = {619},
  pages   = {129153},
  year    = {2025},
  doi     = {10.1016/j.neucom.2024.129153}
}
```

## 🙏 Acknowledgements

The code builds on PyTorch and torchvision. The pixel-difference operators follow the ideas of PiDiNet (Pixel Difference Networks); the ConvNeXt-V2 block follows the official ConvNeXt-V2 implementation. Evaluation follows the Berkeley BSDS500 boundary benchmark.

<details>
<summary>Related citations</summary>

```bibtex
@inproceedings{su2021pidinet,
  title     = {Pixel Difference Networks for Efficient Edge Detection},
  author    = {Su, Zhuo and Liu, Wenzhe and Yu, Zitong and Hu, Dewen and
               Liao, Qing and Tian, Qi and Pietik{\"a}inen, Matti and Liu, Li},
  booktitle = {Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages     = {5117--5127},
  year      = {2021}
}

@article{arbelaez2011contour,
  title   = {Contour Detection and Hierarchical Image Segmentation},
  author  = {Arbel{\'a}ez, Pablo and Maire, Michael and Fowlkes, Charless and Malik, Jitendra},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume  = {33},
  number  = {5},
  pages   = {898--916},
  year    = {2011}
}

@inproceedings{woo2023convnextv2,
  title     = {ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders},
  author    = {Woo, Sanghyun and Debnath, Shoubhik and Hu, Ronghang and Chen, Xinlei and
               Liu, Zhuang and Kweon, In So and Xie, Saining},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {16133--16142},
  year      = {2023}
}
```

</details>

## 📄 License

This project is released under the [MIT License](LICENSE).
