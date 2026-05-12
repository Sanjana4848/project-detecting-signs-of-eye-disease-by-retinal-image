import os
import json
import random
import shutil
import pandas as pd
from tqdm import tqdm

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "mini_vqa_v2", "images", "dataset")
OUTPUT_DIR  = os.path.join(BASE_DIR, "mini_vqa_v2")
IMAGES_OUT  = os.path.join(OUTPUT_DIR, "images")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(IMAGES_OUT, exist_ok=True)

DISEASE_MAP = {
    "cataract":             "cataract",
    "diabetic_retinopathy": "diabetic retinopathy",
    "glaucoma":             "glaucoma",
    "normal":               "normal"
}

QA_TEMPLATES = {
    "cataract": [
        ("Is there any abnormality?",                       "yes"),
        ("What is the diagnosis?",                          "cataract"),
        ("What kind of eye disease is shown?",              "cataract"),
        ("Is the lens of the eye cloudy?",                  "yes"),
        ("Can this condition cause blindness?",             "yes"),
        ("What might be the treatment for this condition?", "surgery"),
    ],
    "diabetic retinopathy": [
        ("Is there any abnormality?",                       "yes"),
        ("What is the diagnosis?",                          "diabetic retinopathy"),
        ("What kind of eye disease is shown?",              "diabetic retinopathy"),
        ("Is this condition related to diabetes?",          "yes"),
        ("Can this condition cause blindness?",             "yes"),
        ("What might be the treatment for this condition?", "laser treatment"),
    ],
    "glaucoma": [
        ("Is there any abnormality?",                       "yes"),
        ("What is the diagnosis?",                          "glaucoma"),
        ("What kind of eye disease is shown?",              "glaucoma"),
        ("Is the optic nerve damaged?",                     "yes"),
        ("Can this condition cause blindness?",             "yes"),
        ("What might be the treatment for this condition?", "eye drops or surgery"),
    ],
    "normal": [
        ("Is there any abnormality?",                       "no"),
        ("What is the diagnosis?",                          "normal"),
        ("What kind of eye disease is shown?",              "none"),
        ("Is the eye healthy?",                             "yes"),
        ("Can this condition cause blindness?",             "no"),
        ("What might be the treatment for this condition?", "no treatment needed"),
    ],
}

print("\n Checking your dataset folder...")
if not os.path.exists(DATASET_DIR):
    print(f"\n ERROR: dataset folder not found at:\n  {DATASET_DIR}")
    exit()

found = [f for f in os.listdir(DATASET_DIR) if os.path.isdir(os.path.join(DATASET_DIR, f))]
print(f" Found classes: {found}")

print("\n Building Q-A pairs from your eye disease images...")
all_data = []
image_count = 0

for folder_name, disease_label in DISEASE_MAP.items():
    folder_path = os.path.join(DATASET_DIR, folder_name)
    if not os.path.exists(folder_path):
        print(f"  WARNING: {folder_path} not found, skipping...")
        continue

    images = [f for f in os.listdir(folder_path)
              if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    print(f"  {folder_name}: {len(images)} images")

    for img_file in tqdm(images, desc=f"  {folder_name}"):
        src_path     = os.path.join(folder_path, img_file)
        new_img_name = f"{folder_name}_{img_file}"
        dst_path     = os.path.join(IMAGES_OUT, new_img_name)
        shutil.copy2(src_path, dst_path)

        for question, answer in QA_TEMPLATES[disease_label]:
            all_data.append({
                "image_id":   image_count,
                "question_id": f"{image_count}_{question[:10].replace(' ','_')}",
                "question":   question,
                "answer":     answer,
                "disease":    disease_label,
                "image_path": f"images/{new_img_name}"
            })
        image_count += 1

random.seed(42)
random.shuffle(all_data)

json_path = os.path.join(OUTPUT_DIR, "qa_pairs.json")
csv_path  = os.path.join(OUTPUT_DIR, "metadata.csv")

with open(json_path, "w") as f:
    json.dump(all_data, f, indent=2, ensure_ascii=False)

pd.DataFrame(all_data).to_csv(csv_path, index=False)

print(f"\n Done!")
print(f"  Images processed: {image_count}")
print(f"  Q-A pairs total : {len(all_data)}")
print(f"  CSV saved       : {csv_path}")
df = pd.DataFrame(all_data)
for d in df['disease'].unique():
    print(f"  {d:<25}: {len(df[df['disease']==d])} Q-A pairs")
print(f"\n Now run: python train.py")
