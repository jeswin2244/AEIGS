import os
import shutil
from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
DATA_YAML = BASE_DIR / "aegis_weapons_dataset" / "data.yaml"
OUTPUT_WEIGHTS = BASE_DIR / "weapon_yolov8n.pt"

def main():
    print("=" * 60)
    print("AEGIS YOLOv8 Weapon Detection Model Training")
    print("Classes: 0: gun, 1: knife, 2: scissors, 3: baseball bat")
    print(f"Dataset config: {DATA_YAML}")
    print("=" * 60)
    
    # Load base YOLOv8n model
    model = YOLO("yolov8n.pt")
    
    # Train model on our curated 1000-image dataset (250 distinct per category)
    print("[*] Starting transfer learning / fine-tuning...")
    results = model.train(
        data=str(DATA_YAML),
        epochs=8,
        imgsz=416,
        batch=16,
        workers=2,
        device="cpu",
        project=str(BASE_DIR / "runs" / "detect"),
        name="aegis_weapons",
        exist_ok=True,
        verbose=True
    )
    
    # Best weights path
    best_pt = BASE_DIR / "runs" / "detect" / "aegis_weapons" / "weights" / "best.pt"
    if best_pt.exists():
        shutil.copy2(best_pt, OUTPUT_WEIGHTS)
        print(f"\n[+] Successfully saved trained model to: {OUTPUT_WEIGHTS}")
    else:
        last_pt = BASE_DIR / "runs" / "detect" / "aegis_weapons" / "weights" / "last.pt"
        if last_pt.exists():
            shutil.copy2(last_pt, OUTPUT_WEIGHTS)
            print(f"\n[+] Saved latest model to: {OUTPUT_WEIGHTS}")
        else:
            print("[-] Warning: weights file not found directly in expected path.")
            
    # Verify the new model classes
    if OUTPUT_WEIGHTS.exists():
        trained_model = YOLO(str(OUTPUT_WEIGHTS))
        print(f"\n[+] Verification: Model loaded successfully!")
        print(f"    Class names: {trained_model.names}")

if __name__ == "__main__":
    main()
