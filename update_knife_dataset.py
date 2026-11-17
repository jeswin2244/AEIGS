import os
import shutil
import hashlib
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "aegis_weapons_dataset"

SOURCES = [
    ("Roboflow Universe: ntut-zy5y0/knife-bq0km", BASE_DIR / "temp_knife_ntut"),
    ("Roboflow Universe: kaibin/knife-7uvia", BASE_DIR / "temp_knife_kaibin"),
    ("Roboflow Universe: s-workspace-d39qq/knife-cqnb0", BASE_DIR / "temp_knife_check")
]

def main():
    print("[*] Rebuilding Knife Dataset with exactly 1,000 completely distinct images...")
    
    # Remove previous knife images and labels
    for split in ["train", "val"]:
        img_dir = OUTPUT_DIR / "images" / split
        lbl_dir = OUTPUT_DIR / "labels" / split
        for f in os.listdir(img_dir):
            if f.startswith("knife"):
                (img_dir / f).unlink(missing_ok=True)
        for f in os.listdir(lbl_dir):
            if f.startswith("knife"):
                (lbl_dir / f).unlink(missing_ok=True)
                
    collected_knives = []
    seen_hashes = set()
    seen_stems = set()
    
    for source_name, src_dir in SOURCES:
        if not src_dir.exists():
            continue
        print(f"Scanning source: {source_name}...")
        for split in ["train", "valid", "val", "test"]:
            img_folder = src_dir / split / "images"
            lbl_folder = src_dir / split / "labels"
            if not img_folder.exists():
                continue
                
            for img_file in os.listdir(img_folder):
                lbl_file = Path(img_file).stem + ".txt"
                lbl_path = lbl_folder / lbl_file
                if not lbl_path.exists():
                    continue
                    
                with open(lbl_path, "r", encoding="utf-8") as lf:
                    lines = lf.read().strip().splitlines()
                if not lines:
                    continue
                    
                # Format boxes to class 1 (knife)
                formatted_boxes = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        formatted_boxes.append("1 " + " ".join(parts[1:]))
                if not formatted_boxes:
                    continue
                    
                img_path = img_folder / img_file
                with open(img_path, "rb") as im_f:
                    h = hashlib.md5(im_f.read()).hexdigest()
                    
                base_stem = img_file.split("_jpg.rf.")[0].split(".")[0]
                
                # Enforce strict uniqueness: no duplicate file hashes and no duplicate base stems
                if h not in seen_hashes and base_stem not in seen_stems:
                    seen_hashes.add(h)
                    seen_stems.add(base_stem)
                    collected_knives.append({
                        "img_path": img_path,
                        "boxes": formatted_boxes,
                        "source": source_name,
                        "stem": base_stem,
                        "md5": h
                    })
                    if len(collected_knives) >= 1000:
                        break
            if len(collected_knives) >= 1000:
                break
        if len(collected_knives) >= 1000:
            break
            
    print(f"\n[+] Successfully gathered {len(collected_knives)} verified, distinct knife images!")
    print(f"    Unique MD5 Hashes: {len(seen_hashes)}")
    print(f"    Unique Underlying Photo Stems: {len(seen_stems)}")
    
    # 800 train / 200 val split
    train_knives = collected_knives[:800]
    val_knives = collected_knives[800:1000]
    
    manifest = []
    for split, items in [("train", train_knives), ("val", val_knives)]:
        for idx, item in enumerate(items):
            dest_name = f"knife_distinct_{idx:04d}_{item['img_path'].name}"
            dest_img = OUTPUT_DIR / "images" / split / dest_name
            dest_lbl = OUTPUT_DIR / "labels" / split / (Path(dest_name).stem + ".txt")
            
            shutil.copy2(item["img_path"], dest_img)
            with open(dest_lbl, "w", encoding="utf-8") as f:
                f.write("\n".join(item["boxes"]) + "\n")
                
            manifest.append({
                "filename": dest_name,
                "split": split,
                "source": item["source"],
                "md5": item["md5"],
                "base_stem": item["stem"]
            })
            
    manifest_path = BASE_DIR / "knife_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        
    print(f"[+] Saved knife manifest to: {manifest_path}")
    print(f"    Train knife images: {len(train_knives)}")
    print(f"    Validation knife images: {len(val_knives)}")
    print(f"    Total knife images added: {len(train_knives) + len(val_knives)}")

if __name__ == "__main__":
    main()
