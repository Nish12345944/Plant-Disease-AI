import os
from pathlib import Path

BASE = Path("corn_phenotyping")

directories = [
    BASE / "datasets/processed/disease_classification/train",
    BASE / "datasets/processed/disease_classification/val",
    BASE / "datasets/processed/disease_classification/test",
    BASE / "datasets/processed/disease_detection",
    BASE / "datasets/manifests",
    BASE / "src/data",
    BASE / "src/models",
    BASE / "src/training",
    BASE / "src/evaluation",
    BASE / "outputs",
]

for d in directories:
    d.mkdir(parents=True, exist_ok=True)
    gitkeep = d / ".gitkeep"
    if not gitkeep.exists():
        gitkeep.touch()

# Add __init__.py files in src modules for clean Python packaging
src_init_dirs = [
    BASE / "src",
    BASE / "src/data",
    BASE / "src/models",
    BASE / "src/training",
    BASE / "src/evaluation",
]

for d in src_init_dirs:
    init_file = d / "__init__.py"
    if not init_file.exists():
        init_file.touch()

print("Structure created successfully.")
