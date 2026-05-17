"""
Script de verificação de instalação
Rode este script para verificar se todas as dependências foram instaladas corretamente.
"""

import sys

def check_imports():
    """Testa se todas as bibliotecas necessárias estão instaladas."""
    print("=" * 60)
    print("VERIFICANDO INSTALAÇÃO DAS BIBLIOTECAS")
    print("=" * 60)
    
    libraries = {
        "torch": "PyTorch",
        "torchvision": "TorchVision",
        "segmentation_models_pytorch": "Segmentation Models PyTorch",
        "pycocotools": "COCO Tools",
        "cv2": "OpenCV",
        "albumentations": "Albumentations",
        "numpy": "NumPy",
        "pandas": "Pandas",
        "matplotlib": "Matplotlib",
        "tqdm": "TQDM",
    }
    
    failed = []
    
    for module, name in libraries.items():
        try:
            __import__(module)
            print(f"✓ {name:35s} OK")
        except ImportError as e:
            print(f"✗ {name:35s} FALTANDO")
            failed.append(name)
    
    print("\n" + "=" * 60)
    
    if failed:
        print("ERRO: Bibliotecas faltando:")
        for lib in failed:
            print(f"  - {lib}")
        print("\nInstale com: pip install -r requirements.txt")
        return False
    else:
        print("✓ TODAS AS BIBLIOTECAS INSTALADAS COM SUCESSO!")
        print("=" * 60)
        return True


def check_cuda():
    """Verifica se CUDA está disponível para PyTorch."""
    import torch
    
    print("\n" + "=" * 60)
    print("VERIFICANDO GPU / CUDA")
    print("=" * 60)
    
    print(f"PyTorch versão      : {torch.__version__}")
    print(f"CUDA disponível     : {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA versão         : {torch.version.cuda}")
        print(f"GPU detectada       : {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM total          : {props.total_memory / 1e9:.2f} GB")
        print(f"Compute Capability  : {props.major}.{props.minor}")
        print(f"AMP disponível      : Sim")
        print("\n✓ GPU PRONTA PARA TREINAR!")
    else:
        print("\n⚠ GPU NÃO DETECTADA")
        print("O treinamento funcionará, mas será MUITO LENTO no CPU.")
        print("\nSoluções:")
        print("1. Verifique se o driver NVIDIA está instalado")
        print("2. Reinstale PyTorch com CUDA:")
        print("   conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia")
    
    print("=" * 60)


def check_dataset():
    """Verifica se os arquivos do dataset estão presentes."""
    from pathlib import Path
    
    print("\n" + "=" * 60)
    print("VERIFICANDO DATASET COCO")
    print("=" * 60)
    
    base_path = Path(r"C:\Users\soninho\Desktop\projeto segmentaçao")
    images_dir = base_path / "val2017"
    annotations_file = base_path / "annotations" / "instances_val2017.json"
    
    if images_dir.exists():
        n_images = len(list(images_dir.glob("*.jpg")))
        print(f"✓ Pasta de imagens encontrada: {images_dir}")
        print(f"  Total de imagens: {n_images}")
    else:
        print(f"✗ Pasta de imagens NÃO encontrada: {images_dir}")
    
    if annotations_file.exists():
        print(f"✓ Arquivo de anotações encontrado: {annotations_file}")
    else:
        print(f"✗ Arquivo de anotações NÃO encontrado: {annotations_file}")
        print("\n  Baixe em:")
        print("  http://images.cocodataset.org/annotations/annotations_trainval2017.zip")
        print("  Extraia a pasta 'annotations' na pasta do projeto")
    
    print("=" * 60)


if __name__ == "__main__":
    # Verificar bibliotecas
    libs_ok = check_imports()
    
    if libs_ok:
        # Verificar GPU
        check_cuda()
        
        # Verificar dataset
        check_dataset()
        
        print("\n" + "=" * 60)
        print("RESUMO")
        print("=" * 60)
        print("Se todas as verificações passaram, você está pronto para treinar!")
        print("Abra o notebook: 02_treinar_segmentacao.ipynb")
        print("=" * 60)
    else:
        sys.exit(1)
