# CoReD: Common Representation Decoupling for Generalized Synthetic Image Detection


[yingjie Xu](), [Linchao Zhang](), [Zhiyao Zhao](), [Xiaohui Li](), [Zhihan Yang](), [Wenbo Lu]()

China Electronics Technology Group Corporation, CETC

# **Overall Pipeline**
<p align="center">
<img src="./assets/CoReD.png" width="950px" alt="overall pipeline", align="center">
</p>

---

## 🛠️ Installation
### 1) Environment (Training & Detection)

```bash
conda create -n CoReD python=3.10.14 -y
conda activate CoReD
pip install -r requirements.txt
```

## 📂 Data Preparation

- Download **CoReD_20260501.pth** from the provided [Google Drive link](https://drive.google.com/drive/folders/1zcLE6-M_4eDH8uls0ufX2HK2jHqX1WYI?usp=sharing).
- Download CLIP weights (ViT-L/14) from [Hugging Face](https://huggingface.co/openai/clip-vit-large-patch14).

---

## 🚀 Usage

### 1) Training

The training code will be released after the article is accepted for publication.

### 2) Inference / Testing

```bash
conda activate CoReD

bash scripts/inference.sh
```

## 🙏 Acknowledgments

This repository borrows partially from the [C2P-CLIP](https://github.com/chuangchuangtan/C2P-CLIP-DeepfakeDetection), [NPR](https://github.com/chuangchuangtan/NPR-DeepfakeDetection).
