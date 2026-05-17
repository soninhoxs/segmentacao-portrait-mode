# Guia de Configuração do Ambiente - Projeto Segmentação

## Opção 1: Usando Anaconda (Recomendado para Windows + RTX 3050)

### Passo 1: Abrir o Anaconda Prompt
- Procure por "Anaconda Prompt" no menu Iniciar do Windows
- Abra como administrador (clique com botão direito → Executar como administrador)

### Passo 2: Navegar até a pasta do projeto
```bash
cd "C:\Users\soninho\Desktop\projeto segmentaçao"
```

### Passo 3: Criar o ambiente virtual
```bash
conda create -n segmentacao python=3.10 -y
```

### Passo 4: Ativar o ambiente
```bash
conda activate segmentacao
```

### Passo 5: Instalar PyTorch com CUDA (para RTX 3050)
```bash
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y
```
> **Nota:** Se você tiver CUDA 12.x instalado, use `pytorch-cuda=12.1`

### Passo 6: Instalar as demais bibliotecas
```bash
pip install -r requirements.txt
```

### Passo 7: Registrar o ambiente no Jupyter
```bash
python -m ipykernel install --user --name=segmentacao --display-name="Python (Segmentacao)"
```

### Passo 8: Verificar instalação
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA disponível: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"Nenhuma\"}')"
```

**Saída esperada:**
```
PyTorch: 2.x.x+cu118
CUDA disponível: True
GPU: NVIDIA GeForce RTX 3050
```

---

## Opção 2: Usando pip + venv (alternativa)

### Windows PowerShell/CMD:
```bash
cd "C:\Users\soninho\Desktop\projeto segmentaçao"
python -m venv venv
venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

---

## Como usar o ambiente

### No Jupyter Notebook:
1. Abra o Anaconda Navigator
2. Certifique-se de que o ambiente "segmentacao" está selecionado no dropdown superior
3. Lance o Jupyter Notebook
4. Ao abrir o notebook `02_treinar_segmentacao.ipynb`, clique em:
   - **Kernel → Change kernel → Python (Segmentacao)**

### No Cursor/VS Code:
1. Abra o notebook
2. Clique em "Select Kernel" (canto superior direito)
3. Escolha: **Python (Segmentacao)**

---

## Solução de Problemas

### Erro: "CUDA not available"
- Verifique se o driver NVIDIA está atualizado: https://www.nvidia.com/Download/index.aspx
- Reinstale PyTorch com CUDA: `conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia -y`

### Erro ao instalar pycocotools no Windows
- Instale as Build Tools: https://visualstudio.microsoft.com/visual-cpp-build-tools/
- Ou instale via conda: `conda install -c conda-forge pycocotools`

### Arquivo de anotações não encontrado
- Baixe em: http://images.cocodataset.org/annotations/annotations_trainval2017.zip
- Extraia a pasta `annotations` dentro de `C:\Users\soninho\Desktop\projeto segmentaçao`

---

## Estrutura de pastas esperada:
```
C:\Users\soninho\Desktop\projeto segmentaçao\
├── 02_treinar_segmentacao.ipynb
├── requirements.txt
├── val2017/                    # 5000 imagens
│   ├── 000000000139.jpg
│   ├── 000000000285.jpg
│   └── ...
├── annotations/                # IMPORTANTE: baixar separadamente
│   └── instances_val2017.json
├── checkpoints/                # será criado automaticamente
└── outputs/                    # será criado automaticamente
```
