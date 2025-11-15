import numpy as np
import joblib
import easyocr
from PIL import Image
import torchvision.transforms as T
from torchvision import models
import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load models
clf = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# OCR reader
reader = easyocr.Reader(['en'], gpu=(DEVICE == "cuda"))

# ResNet model
resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
resnet.fc = torch.nn.Identity()
resnet = resnet.to(DEVICE)
resnet.eval()

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])

def extract_img_feat(img):
    with torch.no_grad():
        x = transform(img).unsqueeze(0).to(DEVICE)
        return resnet(x).cpu().numpy().reshape(-1)

def predict(img_path):
    img = Image.open(img_path).convert("RGB")

    # OCR TEXT
    ocr_result = reader.readtext(np.array(img))
    ocr_text = " ".join([t[1] for t in ocr_result])

    # Image + Text features
    img_feat = extract_img_feat(img)
    text_feat = vectorizer.transform([ocr_text]).toarray()[0]

    X = np.hstack([img_feat, text_feat])
    pred = clf.predict([X])[0]
    prob = clf.predict_proba([X])[0][pred]

    return pred, prob, ocr_text

if __name__ == "__main__":
    path = input("Enter path to meme image: ")
    label, conf, text = predict(path)
    print("\nOCR Text:", text)
    print("Prediction:", "OFFENSIVE" if label == 1 else "NON-OFFENSIVE")
    print("Confidence:", round(conf * 100, 2), "%")
