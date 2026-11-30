import os
from pathlib import Path

BASE = Path("corn_phenotyping/datasets")

folders = [
    # raw/field_images
    BASE / "raw/field_images/whole_plant",
    BASE / "raw/field_images/field_overview",
    BASE / "raw/field_images/diseased_plants",
    BASE / "raw/field_images/physically_damaged",
    BASE / "raw/field_images/abnormal_growth",

    # raw/field_videos
    BASE / "raw/field_videos/healthy_fields",
    BASE / "raw/field_videos/diseased_fields",
    BASE / "raw/field_videos/damaged_plants",
    BASE / "raw/field_videos/mixed_conditions",

    # raw/longitudinal
    BASE / "raw/longitudinal/plant_images",
    BASE / "raw/longitudinal/plant_observations",

    # annotations
    BASE / "annotations/disease_lesions",
    BASE / "annotations/physical_damage",
    BASE / "annotations/whole_plant_detection",
    BASE / "annotations/plant_instances",
    BASE / "annotations/field_tracking",

    # metadata & splits
    BASE / "metadata",
    BASE / "splits",
]

for folder in folders:
    folder.mkdir(parents=True, exist_ok=True)
    gitkeep = folder / ".gitkeep"
    if not gitkeep.exists():
        gitkeep.touch()

print("Directories created successfully.")
