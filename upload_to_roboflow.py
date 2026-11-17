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

def get_samples_per_class(n_per_class=25):
    img_dir = DATASET_DIR / "images" / "train"
    lbl_dir = DATASET_DIR / "labels" / "train"
    
    samples = {"gun": [], "knife": [], "scissors": [], "baseball_bat": []}
    
    for f in os.listdir(img_dir):
        for k in samples.keys():
            if f.startswith(k) and len(samples[k]) < n_per_class:
                lbl_file = Path(f).stem + ".txt"
                if (lbl_dir / lbl_file).exists():
                    samples[k].append((img_dir / f, lbl_dir / lbl_file))
                break
    
    all_uploads = []
    for k, v in samples.items():
        all_uploads.extend(v)
    return all_uploads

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
    uploads = get_samples_per_class(n_per_class=25)
    print(f"[*] Starting parallel upload of {len(uploads)} labeled samples across all 4 weapon classes to Roboflow...")
    
    success_count = 0
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(upload_single, item) for item in uploads]
        for future in as_completed(futures):
            ok, msg = future.result()
            if ok:
                success_count += 1
                if success_count % 10 == 0 or success_count == len(uploads):
                    print(f"    [Roboflow Upload] {success_count}/{len(uploads)} images & annotations uploaded.")
            else:
                print(f"    [Error] {msg}")
                
    print(f"[+] Roboflow Upload Complete! Successfully uploaded {success_count} labeled images.")

if __name__ == "__main__":
    main()
