# 🎭 Portrait Mode AI - Segmentação de Pessoas

### Sistema de Segmentação Semântica usando U-Net para Efeito Portrait Mode

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**Desenvolvido por:** [@soninhoxs](https://github.com/soninhoxs)  
**2026**

[Demo](#) • [Características](#-características) • [Instalação](#-instalação) • [Resultados](#-resultados-do-modelo) • [Arquitetura](#️-arquitetura)

---

## 📊 Resultados do Modelo

| Métrica | Valor |
|---------|-------|
| **Modelo** | U-Net + ResNet34 (21M parâmetros) |
| **IoU (Intersection over Union)** | **72.21%** |
| **Dice Score** | **82.29%** |
| **Dataset** | COCO val2017 (3.000 imagens) |
| **Inferência** | ~45ms (RTX 3050) |

![Training Curves](outputs/training_curves.png)

### Desempenho

* ✅ Segmentação pixel a pixel de alta precisão
* ✅ Recorte perfeito de silhuetas (cabelo, mãos, roupas)
* ✅ Separação precisa pessoa/fundo em cenários complexos
* ✅ Otimizado para GPU NVIDIA (Mixed Precision)

![Predictions](outputs/predictions.png)

---

## ✨ Características

### 🎯 Modelo (U-Net)

* ✅ Transfer Learning com ResNet34 (ImageNet)
* ✅ Fine-tuning em duas fases (encoder congelado → descongelado)
* ✅ Loss combinada: Dice + BCE (numericamente estável)
* ✅ Mixed Precision (AMP) → ~2× velocidade, -40% VRAM
* ✅ Gradient clipping + learning rate scheduler (Cosine Annealing)
* ✅ Early stopping com checkpoint automático

### 📊 Pipeline de Treino

* ✅ Reprodutibilidade total (`set_seed(42)`)
* ✅ Data augmentation com Albumentations
* ✅ Normalização ImageNet (mean/std)
* ✅ Métricas IoU e Dice além do loss
* ✅ Checkpoint completo (model + optimizer + epoch + métricas)

### 🔧 Otimizações

* ✅ Correção crítica: máscaras COCO são binárias (0/1)
* ✅ Suporte a caracteres especiais no caminho (Windows)
* ✅ Validação automática de arquivos de imagem
* ✅ DataLoader otimizado para Windows

---

## 🏗️ Arquitetura

```
┌─────────────────────────────────────────────────────────────┐
│                    Input Image (RGB)                        │
│                    512x512 pixels                           │
└────────────────────┬────────────────────────────────────────┘
                     │ Normalização ImageNet
                     │ Data Augmentation (treino)
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                 U-Net Encoder (ResNet34)                    │
│  - Pré-treinado ImageNet                                    │
│  - 4 blocos de convolução                                   │
│  - Downsampling progressivo (512→256→128→64→32)            │
│  - Features extraídas: bordas, texturas, formas            │
└────────────────────┬────────────────────────────────────────┘
                     │ Bottleneck (32x32x512)
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                 U-Net Decoder                               │
│  - Upsampling progressivo (32→64→128→256→512)              │
│  - Skip connections do encoder                             │
│  - Reconstrução da segmentação pixel a pixel               │
└────────────────────┬────────────────────────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────────────────────────┐
│            Máscara de Segmentação (512x512)                │
│  - Valores: 0.0 (fundo) ou 1.0 (pessoa)                    │
│  - Silhueta completa da pessoa                             │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Estrutura do Projeto

```
projeto-segmentacao/
├── 📓 02_treinar_segmentacao.ipynb    # Notebook principal de treinamento
├── 📄 requirements.txt                 # Dependências Python
├── 📄 SETUP_AMBIENTE.md                # Guia de instalação detalhado
├── 🐍 verificar_instalacao.py          # Script de verificação
├── 📄 README.md                        # Este arquivo
├── 🚫 .gitignore                       # Arquivos ignorados
│
├── 📂 outputs/                         # Resultados do treino
│   ├── training_curves.png            # Curvas de loss/IoU/Dice
│   ├── predictions.png                # Visualização de predições
│   └── segmentation_weights.pth       # Pesos finais (85MB)
│
├── 📂 checkpoints/                     # Checkpoints durante treino
│   └── best_model.pth                 # Melhor modelo (completo)
│
├── 📂 val2017/                         # Dataset COCO (não versionado)
│   └── *.jpg                          # 5.000 imagens
│
└── 📂 annotations/                     # Anotações COCO (não versionado)
    └── instances_val2017.json         # Máscaras de segmentação
```

---

## 🚀 Instalação

### Pré-requisitos

* Python 3.10+
* NVIDIA GPU com CUDA 11.8+ (RTX 3050 ou superior)
* 10GB+ de espaço em disco para o dataset
* Anaconda ou venv

### 1️⃣ Clonar o Repositório

```bash
git clone https://github.com/soninhoxs/segmentacao-portrait-mode.git
cd segmentacao-portrait-mode
```

### 2️⃣ Criar Ambiente Virtual

```bash
# Windows (Anaconda)
conda create -n segmentacao python=3.10 -y
conda activate segmentacao

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

### 3️⃣ Instalar PyTorch com CUDA

```bash
# Com GPU (CUDA 11.8)
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y

# Sem GPU (apenas CPU - muito lento)
pip install torch torchvision
```

### 4️⃣ Instalar Dependências

```bash
pip install -r requirements.txt
```

### 5️⃣ Baixar Dataset COCO

```bash
# Baixar imagens val2017 (1GB)
wget http://images.cocodataset.org/zips/val2017.zip
unzip val2017.zip

# Baixar anotações (241MB)
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
unzip annotations_trainval2017.zip
```

**Estrutura esperada:**
```
segmentacao-portrait-mode/
├── val2017/
├── annotations/
│   └── instances_val2017.json
└── ...
```

### 6️⃣ Verificar Instalação

```bash
python verificar_instalacao.py
```

Deve exibir:
```
✓ Todas as bibliotecas instaladas
✓ GPU detectada: NVIDIA GeForce RTX 3050
✓ Dataset COCO encontrado (5000 imagens)
```

---

## 🎯 Como Usar

### Treinar o Modelo

```bash
# Abrir Jupyter
jupyter notebook 02_treinar_segmentacao.ipynb
```

Ou no **Cursor/VS Code**: abra o notebook e execute as células em ordem.

**Tempo de treino:**
* RTX 3050: ~2-3 horas (50 epochs)
* RTX 3060/3070: ~1-2 horas
* CPU: ~20+ horas (não recomendado)

### Fazer Inferência (TO DO)

```python
import torch
import segmentation_models_pytorch as smp
from PIL import Image
import numpy as np

# Carregar modelo
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None,
)
model.load_state_dict(
    torch.load("outputs/segmentation_weights.pth", 
               map_location="cpu", weights_only=True)
)
model.eval()

# Processar imagem
# (normalização ImageNet + preprocessing necessário)
# ...
```

---

## 🧪 Metodologia de Treinamento

### Transfer Learning em 2 Fases

**Fase 1 (5 epochs):**
* Encoder ResNet34 **congelado** (pesos ImageNet preservados)
* Apenas decoder treina com `lr=2e-4`
* Aprendizado rápido da tarefa de segmentação

**Fase 2 (45 epochs):**
* Encoder **descongelado** com `lr=2e-5` (10× menor)
* Fine-tuning completo de toda a rede
* Ajuste fino para o domínio COCO

### Técnicas de Otimização

| Técnica | Benefício |
|---------|-----------|
| **Mixed Precision (AMP)** | ~2× velocidade, -40% VRAM |
| **Gradient Clipping** | Evita explosão de gradiente |
| **Cosine Annealing** | LR decai suavemente |
| **Data Augmentation** | Flip, rotação, elastic transform |
| **Early Stopping** | Para quando não há melhoria |

### Preprocessamento

* **Crop:** Longest side → 512px (preserva aspect ratio)
* **Padding:** Completa para 512x512 (border constant)
* **Normalização:** ImageNet mean/std
* **Augmentation:** Albumentations (flip, brightness, rotação, elastic)

### Loss Function

```python
Loss = 0.5 * DiceLoss + 0.5 * BCEWithLogitsLoss
```

* **Dice Loss:** Otimiza sobreposição de máscaras (IoU)
* **BCE Loss:** Mantém calibração pixel a pixel
* **Logits:** Evita dupla passagem pelo sigmoid (mais estável)

---

## 📊 Melhorias Implementadas

| Categoria | Melhoria |
|-----------|----------|
| **Correção crítica** | Máscara COCO é binária (0/1) — não dividir por 255 |
| **Reprodutibilidade** | `set_seed(42)` em torch/numpy/random/cudnn |
| **Normalização** | Média e std ImageNet nas imagens |
| **Augmentação** | Flip, brightness, rotação, elastic transform |
| **Loss** | `DiceLoss + BCEWithLogitsLoss` (numericamente estável) |
| **Fine-tuning** | Encoder congelado → descongelado com LR 10× menor |
| **Precisão mista** | AMP + GradScaler (~2× velocidade, -40% VRAM) |
| **Gradientes** | `zero_grad(set_to_none=True)` + clip norm 1.0 |
| **Scheduler** | Cosine Annealing |
| **Checkpoint** | Salva model + optimizer + epoch + métricas |
| **Métricas** | IoU e Dice score além do loss |
| **Windows** | Suporte a caracteres especiais no caminho |

---

## 🎨 Próximos Passos

- [ ] **Conversão para ONNX** para inferência mais rápida
- [ ] **API REST em FastAPI** para servir o modelo
- [ ] **Interface web (ASP.NET Core)** para upload de imagens
- [ ] **Implementação do efeito Portrait Mode** (blur no fundo)
- [ ] **Suporte a vídeo** em tempo real
- [ ] **Deploy** (Docker + Railway/Render)

---

## 🤝 Contribuindo

Contribuições são bem-vindas! Para contribuir:

1. Fork o projeto
2. Crie uma branch (`git checkout -b feature/NovaFeature`)
3. Commit suas mudanças (`git commit -m 'Add: Nova feature'`)
4. Push para a branch (`git push origin feature/NovaFeature`)
5. Abra um Pull Request

---

## 📝 Licença

MIT License - veja [LICENSE](LICENSE) para detalhes.

---

## 👤 Autor

**[@soninhoxs](https://github.com/soninhoxs)**  
📧 srick8552@gamil.com

---

## 🙏 Agradecimentos

* PyTorch e TorchVision pela excelente biblioteca
* Segmentation Models PyTorch pelo wrapper U-Net
* COCO Dataset pela qualidade das anotações
* Albumentations pela biblioteca de augmentation
* Comunidade open-source de Machine Learning

---

**⭐ Se este projeto foi útil, considere dar uma estrela!**

**Desenvolvido com ❤️ | 2026**
