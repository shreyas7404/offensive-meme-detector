import os
import argparse
import json
from tqdm import tqdm
import easyocr
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as T
from torchvision import models
import pandas as pd

# --------- Settings ----------
IMAGE_SIZE = 224
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------

def load_image(path):
    img = Image.open(path).convert("RGB")
    return img

def extract_image_feature(model, transform, img):
    with torch.no_grad():
        x = transform(img).unsqueeze(0).to(DEVICE)
        feat = model(x).cpu().numpy().squeeze()
    return feat

def main(data_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    images_dir = os.path.join(data_dir, "img")
    labels_csv = os.path.join(data_dir, "labels.csv")
    if not os.path.exists(labels_csv):
        raise FileNotFoundError(f"{labels_csv} not found")

    df = pd.read_csv(labels_csv)
    reader = easyocr.Reader(['en'], gpu=(DEVICE=="cuda"))

    # pretrained model as feature extractor
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    resnet.eval()
    # remove final classification layer
    resnet.fc = torch.nn.Identity()
    resnet = resnet.to(DEVICE)

    transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]),
    ])

    features = []
    texts = []
    filenames = []
    labels = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        fname = str(row['filename'])
        label = row['label']
        fpath = os.path.join(images_dir, fname)
        if not os.path.exists(fpath):
            print(f"Warning: {fpath} missing, skipping")
            continue

        img = load_image(fpath)

        # OCR
        try:
            ocr_result = reader.readtext(np.array(img))
            # easyocr returns list of (bbox, text, prob)
            text = " ".join([t[1] for t in ocr_result]) if ocr_result else ""
        except Exception as e:
            print("OCR error:", e)
            text = ""

        # Image feature
        feat = extract_image_feature(resnet, transform, img)

        filenames.append(fname)
        texts.append(text)
        features.append(feat)
        labels.append(label)

    # Save arrays and manifest
    features = np.stack(features)  # (N, D)
    np.savez_compressed(os.path.join(out_dir, "image_features.npz"), features=features)
    pd.DataFrame({"filename": filenames, "ocr_text": texts, "label": labels}) \
        .to_csv(os.path.join(out_dir, "manifest.csv"), index=False)
    print("Saved features and manifest to", out_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data", help="data directory containing images/ and labels.csv")
    parser.add_argument("--out-dir", default="features", help="output feature directory")
    args = parser.parse_args()
    main(args.data_dir, args.out_dir)
