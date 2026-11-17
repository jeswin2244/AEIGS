import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from roboflow import Roboflow
from dotenv import load_dotenv

load_dotenv(override=True)

API_KEY = os.getenv("ROBOFLOW_API_KEY")
WORKSPACE = os.getenv("ROBOFLOW_WORKSPACE", "jeswin-george-ml3t3")
PROJECT = os.getenv("ROBOFLOW_PROJECT", "aegis-weapon-detector")

DATASET_DIR = Path(__file__).resolve().parent / "aegis_weapons_dataset"

def upload_single(item):
    img_path, lbl_path = item
    try:
        rf = Roboflow(api_key=API_KEY)
        proj = rf.workspace(WORKSPACE).project(PROJECT)
        res = proj.upload(
            image_path=str(img_path),
            annotation_path=str(lbl_path),
            split="train",
            num_retry_uploads=2
        )
        return True, img_path.name
    except Exception as e:
        return False, f"{img_path.name}: {e}"

def main():
    if not API_KEY:
        print("[!] Error: ROBOFLOW_API_KEY is not set. Please set it in your .env file.")
        return
    img_dir = DATASET_DIR / "images" / "train"
    lbl_dir = DATASET_DIR / "labels" / "train"
    
    knife_files = [f for f in os.listdir(img_dir) if f.startswith("knife_distinct")]
    print(f"[*] Found {len(knife_files)} distinct knife images in train set.")
    
    # Upload 40 distinct knife images to Roboflow project
    to_upload = []
    for f in knife_files[:40]:
        lbl_file = Path(f).stem + ".txt"
        if (lbl_dir / lbl_file).exists():
            to_upload.append((img_dir / f, lbl_dir / lbl_file))
            
    print(f"[*] Uploading {len(to_upload)} new distinct knife images & bounding boxes to Roboflow...")
    
    success = 0
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(upload_single, item) for item in to_upload]
        for fut in as_completed(futures):
            ok, name = fut.result()
            if ok:
                success += 1
                if success % 10 == 0 or success == len(to_upload):
                    print(f"    Uploaded {success}/{len(to_upload)} distinct knives to Roboflow.")
            else:
                print(f"    Failed: {name}")
                
    print(f"[+] Roboflow knife upload complete: {success} distinct knife images uploaded!")

if __name__ == "__main__":
    main()
