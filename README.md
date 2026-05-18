# 🎭 Portrait Mode AI - Segmentação de Pessoas

### Sistema de Segmentação Semântica usando U-Net para Efeito Portrait Mode

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Flask](https://img.shields.io/badge/Flask-API-lightgrey.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**Desenvolvido por:** [@soninhoxs](https://github.com/soninhoxs)  
**2026**

[Características](#-características) • [Instalação](#-instalação) • [API](#-api) • [Resultados](#-resultados-do-modelo) • [Arquitetura](#️-arquitetura)

---

## 📊 Resultados do Modelo

| Métrica | Valor |
|---------|-------|
| **Modelo** | U-Net + ResNet34 (21M parâmetros) |
| **IoU (Intersection over Union)** | **72.87%** |
| **Dice Score** | **82.29%** |
| **Dataset** | COCO val2017 (~22.000 imagens segmentadas) |
| **Resolução de inferência** | 256×256 (interno) |
| **Inferência** | ~45ms (RTX 3050) |

![Training Curves](outputs/training_curves.png)

---

## ✨ Características

### 🎯 Modelo (U-Net)

* ✅ Transfer Learning com ResNet34 (ImageNet)
* ✅ Fine-tuning em duas fases (encoder congelado → descongelado)
* ✅ Loss combinada: Dice + BCE (numericamente estável)
* ✅ Mixed Precision (bfloat16) → ~2× velocidade, -40% VRAM
* ✅ Gradient clipping + Cosine Annealing LR scheduler
* ✅ Early stopping com checkpoint automático do melhor epoch

### 🌐 API (Flask)

* ✅ Servidor web com interface visual moderna
* ✅ Upload de foto por drag & drop
* ✅ **Câmera ao vivo** com processamento em tempo real
* ✅ Efeito Portrait Mode (fundo com blur gaussiano)
* ✅ Controles de intensidade de blur e limiar de máscara
* ✅ Download dos resultados (original, máscara, contorno, portrait)
* ✅ Suporte a imagens em qualquer resolução

### 📊 Pipeline de Treino

* ✅ Reprodutibilidade total (`set_seed(42)`)
* ✅ Data augmentation com Albumentations
* ✅ Normalização ImageNet (mean/std)
* ✅ Métricas IoU e Dice além do loss
* ✅ Checkpoint completo (model + optimizer + epoch + métricas)

---

## 🏗️ Arquitetura

```
┌─────────────────────────────────────────────────────────────┐
│                    Input Image (RGB)                        │
│                  qualquer resolução                         │
└────────────────────┬────────────────────────────────────────┘
                     │ LongestMaxSize → 256px + Padding
                     │ Normalização ImageNet
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                 U-Net Encoder (ResNet34)                    │
│  - Pré-treinado ImageNet                                    │
│  - 4 blocos de convolução                                   │
│  - Downsampling progressivo (256→128→64→32→16)              │
│  - Features extraídas: bordas, texturas, formas             │
└────────────────────┬────────────────────────────────────────┘
                     │ Bottleneck (16x16x512)
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                 U-Net Decoder                               │
│  - Upsampling progressivo (16→32→64→128→256)                │
│  - Skip connections do encoder                              │
│  - Reconstrução da segmentação pixel a pixel                │
└────────────────────┬────────────────────────────────────────┘
                     │ Resize de volta para resolução original
                     ▼
┌─────────────────────────────────────────────────────────────┐
│            Máscara de Segmentação (resolução original)      │
│  - Valores: 0.0 (fundo) ou 1.0 (pessoa)                     │
│  - Aplicação do blur gaussiano no fundo                     │
└─────────────────────────────────────────────────────────────┘
```

---

## 📁 Estrutura do Projeto

```
projeto-segmentacao/
├── 📓 02_treinar_segmentacao.ipynb    # Notebook principal de treinamento
├── 🐍 api_segmentacao.py              # API Flask com inferência e portrait mode
├── 🖥️  iniciar_servidor.bat           # Atalho para iniciar o servidor (Windows)
├── 📄 requirements.txt                # Dependências Python
├── 📄 README.md                       # Este arquivo
├── 🚫 .gitignore
│
├── 📂 templates/
│   └── index.html                    # Interface web (upload + câmera ao vivo)
│
├── 📂 checkpoints/
│   └── best_model.pth                # Melhor modelo treinado (~280 MB)
│
├── 📂 outputs/                        # Resultados gerados pelo treino
│   ├── training_curves.png
│   ├── training_history.json
│   └── test_results.json
│
└── 📂 archive/                        # Dataset (não versionado)
    ├── xtrain/   (~18.700 imagens)
    ├── ytrain/   (~18.700 máscaras)
    ├── xtest/    (~3.700 imagens)
    └── ytest/    (~3.700 máscaras)
```

---

## 🚀 Instalação

### Pré-requisitos

* Python 3.10+
* NVIDIA GPU com CUDA (RTX 3050 ou superior recomendado)
* Anaconda

### 1️⃣ Clonar o Repositório

```bash
git clone https://github.com/soninhoxs/segmentacao-portrait-mode.git
cd segmentacao-portrait-mode
```

### 2️⃣ Criar Ambiente Virtual

```bash
conda create -n segmentacao python=3.10 -y
conda activate segmentacao
```

### 3️⃣ Instalar PyTorch com CUDA

```bash
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y
```

### 4️⃣ Instalar Dependências

```bash
pip install -r requirements.txt
pip install flask pillow
```

---

## 🌐 API

### Iniciar o Servidor

**Windows (mais fácil):** duplo clique em `iniciar_servidor.bat`

**Ou via terminal:**
```bash
conda activate segmentacao
python api_segmentacao.py
```

Acesse **`http://localhost:5000`** no navegador.

### Endpoints

| Método | Rota | Descrição |
|--------|------|-----------|
| `GET` | `/` | Interface web |
| `POST` | `/predict` | Inferência — recebe imagem, retorna máscara + portrait em base64 |

### Exemplo de uso programático

```python
import requests

with open("foto.jpg", "rb") as f:
    resp = requests.post("http://localhost:5000/predict",
        files={"image": f},
        data={"threshold": 0.5, "blur_intensity": 51}
    )

data = resp.json()
# data["portrait"]  → imagem portrait mode (base64 JPEG)
# data["mask"]      → máscara binária (base64 JPEG)
# data["coverage"]  → % de cobertura da pessoa na foto
```

### Câmera ao Vivo

Na interface web, clique na aba **"Camera ao Vivo"**, depois em **"Ligar Camera"**. O modelo processa um frame a cada intervalo configurável (0.5s–5s) e exibe o efeito portrait em tempo real.

---

## 🧪 Metodologia de Treinamento

### Transfer Learning em 2 Fases

**Fase 1 (5 epochs):**
* Encoder ResNet34 **congelado** (pesos ImageNet preservados)
* Apenas decoder treina com `lr=2e-4`

**Fase 2 (45 epochs):**
* Encoder **descongelado** com `lr=2e-5` (10× menor)
* Fine-tuning completo de toda a rede

### Técnicas de Otimização

| Técnica | Benefício |
|---------|-----------|
| **Mixed Precision (bfloat16)** | ~2× velocidade, -40% VRAM |
| **Gradient Clipping** | Evita explosão de gradiente |
| **Cosine Annealing** | LR decai suavemente |
| **Data Augmentation** | Flip, rotação, elastic transform |
| **Early Stopping (patience=10)** | Para quando não há melhoria |
| **Grad Accum (steps=2)** | Batch efetivo de 32 com 6 GB VRAM |

### Loss Function

```python
Loss = 0.5 * DiceLoss + 0.5 * BCEWithLogitsLoss(pos_weight=2.0)
```

---

## 🎨 Próximos Passos

- [ ] Conversão para ONNX para inferência mais rápida
- [ ] Deploy com Docker + Railway/Render
- [ ] Suporte a vídeo (.mp4) com processamento batch

---

## 📝 Licença

MIT License - veja [LICENSE](LICENSE) para detalhes.

---

## 👤 Autor

**[@soninhoxs](https://github.com/soninhoxs)**  
📧 jhss2@cin.ufpe.br

---

## 🙏 Agradecimentos

* PyTorch e TorchVision
* Segmentation Models PyTorch pelo wrapper U-Net
* COCO Dataset pela qualidade das anotações
* Albumentations pela biblioteca de augmentation

---

**⭐ Se este projeto foi útil, considere dar uma estrela!**
