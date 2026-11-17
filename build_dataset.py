import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "aegis_weapons_dataset"

# Target classes
TARGET_NAMES = {
    0: "gun",
    1: "knife",
    2: "scissors",
    3: "baseball bat"
}

# Source paths
WEAPONS_DIR = BASE_DIR / "temp_weapons_dataset"
SCISSORS_DIR = BASE_DIR / "temp_scissors_dataset"
BAT_DIR = BASE_DIR / "temp_baseball_bat_dataset"
BAT_ALT_DIR = BASE_DIR / "temp_bat_dataset"

def ensure_dirs():
    for split in ["train", "val"]:
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

def find_image_for_label(label_name, search_dirs):
    base_stem = Path(label_name).stem
    exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
    for s_dir in search_dirs:
        img_dir = s_dir / "images"
        if not img_dir.exists():
            continue
        for ext in exts:
            candidate = img_dir / f"{base_stem}{ext}"
            if candidate.exists():
                return candidate
    return None

def collect_weapons(target_src_class, target_dst_class, max_count=250, exclude_stems=None):
    if exclude_stems is None:
        exclude_stems = set()
    collected = []
    
    # Check train and valid in temp_weapons_dataset
    for split in ["train", "valid"]:
        lbl_dir = WEAPONS_DIR / split / "labels"
        if not lbl_dir.exists():
            continue
        for lbl_file in os.listdir(lbl_dir):
            if not lbl_file.endswith(".txt"):
                continue
            stem = Path(lbl_file).stem
            if stem in exclude_stems:
                continue
            
            lbl_path = lbl_dir / lbl_file
            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = f.read().strip().splitlines()
            
            # Filter lines matching target_src_class
            matched_boxes = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    if cls_id == target_src_class:
                        matched_boxes.append(f"{target_dst_class} " + " ".join(parts[1:]))
            
            if matched_boxes:
                img_path = find_image_for_label(lbl_file, [WEAPONS_DIR / split])
                if img_path and img_path.exists():
                    collected.append((img_path, matched_boxes, stem))
                    exclude_stems.add(stem)
                    if len(collected) >= max_count:
                        return collected
    return collected

def collect_scissors(target_dst_class=2, max_count=250):
    collected = []
    seen_stems = set()
    for split in ["train", "valid", "test"]:
        lbl_dir = SCISSORS_DIR / split / "labels"
        if not lbl_dir.exists():
            continue
        for lbl_file in os.listdir(lbl_dir):
            if not lbl_file.endswith(".txt"):
                continue
            stem = Path(lbl_file).stem
            if stem in seen_stems:
                continue
            
            lbl_path = lbl_dir / lbl_file
            with open(lbl_path, "r", encoding="utf-8") as f:
                lines = f.read().strip().splitlines()
            
            matched_boxes = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    # In scissors dataset, both 0 (scissor) and 1 (scissors) are scissors
                    cls_id = int(parts[0])
                    if cls_id in (0, 1):
                        matched_boxes.append(f"{target_dst_class} " + " ".join(parts[1:]))
            
            if matched_boxes:
                img_path = find_image_for_label(lbl_file, [SCISSORS_DIR / split])
                if img_path and img_path.exists():
                    collected.append((img_path, matched_boxes, stem))
                    seen_stems.add(stem)
                    if len(collected) >= max_count:
                        return collected
    return collected

def collect_baseball_bats(target_dst_class=3, max_count=250):
    collected = []
    seen_stems = set()
    for base_src in [BAT_DIR, BAT_ALT_DIR]:
        for split in ["train", "valid", "test"]:
            lbl_dir = base_src / split / "labels"
            if not lbl_dir.exists():
                continue
            for lbl_file in os.listdir(lbl_dir):
                if not lbl_file.endswith(".txt"):
                    continue
                stem = Path(lbl_file).stem
                if stem in seen_stems:
                    continue
                
                lbl_path = lbl_dir / lbl_file
                with open(lbl_path, "r", encoding="utf-8") as f:
                    lines = f.read().strip().splitlines()
                
                matched_boxes = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        matched_boxes.append(f"{target_dst_class} " + " ".join(parts[1:]))
                
                if matched_boxes:
                    img_path = find_image_for_label(lbl_file, [base_src / split])
                    if img_path and img_path.exists():
                        collected.append((img_path, matched_boxes, stem))
                        seen_stems.add(stem)
                        if len(collected) >= max_count:
                            return collected
    return collected

def main():
    print("[*] Assembling Aegis Custom Weapons Dataset...")
    ensure_dirs()
    
    used_stems = set()
    print("Collecting 250 distinct 'gun' images...")
    guns = collect_weapons(target_src_class=1, target_dst_class=0, max_count=250, exclude_stems=used_stems)
    print(f"-> Collected {len(guns)} gun images.")
    
    print("Collecting 250 distinct 'knife' images...")
    knives = collect_weapons(target_src_class=2, target_dst_class=1, max_count=250, exclude_stems=used_stems)
    print(f"-> Collected {len(knives)} knife images.")
    
    print("Collecting 250 distinct 'scissors' images...")
    scissors = collect_scissors(target_dst_class=2, max_count=250)
    print(f"-> Collected {len(scissors)} scissors images.")
    
    print("Collecting 250 distinct 'baseball bat' images...")
    bats = collect_baseball_bats(target_dst_class=3, max_count=250)
    print(f"-> Collected {len(bats)} baseball bat images.")
    
    dataset_summary = {
        "gun": guns,
        "knife": knives,
        "scissors": scissors,
        "baseball bat": bats
    }
    
    total_train = 0
    total_val = 0
    
    for cls_name, items in dataset_summary.items():
        print(f"\nProcessing class '{cls_name}' with {len(items)} samples...")
        # 80/20 split: 200 train, 50 val
        split_idx = int(len(items) * 0.8)
        train_items = items[:split_idx]
        val_items = items[split_idx:]
        
        for split, split_items in [("train", train_items), ("val", val_items)]:
            for img_path, boxes, stem in split_items:
                dest_img = OUTPUT_DIR / "images" / split / f"{cls_name.replace(' ', '_')}_{img_path.name}"
                dest_lbl = OUTPUT_DIR / "labels" / split / f"{cls_name.replace(' ', '_')}_{img_path.stem}.txt"
                
                shutil.copy2(img_path, dest_img)
                with open(dest_lbl, "w", encoding="utf-8") as f:
                    f.write("\n".join(boxes) + "\n")
                
                if split == "train":
                    total_train += 1
                else:
                    total_val += 1
                    
    # Generate data.yaml
    yaml_content = f"""path: {OUTPUT_DIR.as_posix()}
train: images/train
val: images/val

names:
  0: gun
  1: knife
  2: scissors
  3: baseball bat

nc: 4
"""
    yaml_path = OUTPUT_DIR / "data.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(yaml_content)
        
    print(f"\n[+] Dataset Build Complete!")
    print(f"    Train images: {total_train}")
    print(f"    Validation images: {total_val}")
    print(f"    Total distinct images: {total_train + total_val}")
    print(f"    Saved data.yaml at: {yaml_path}")

if __name__ == "__main__":
    main()
