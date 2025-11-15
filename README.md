Offensive Meme Detection (AI Mini Project)

This project detects Offensive vs Non-Offensive memes using a simple multimodal AI pipeline.
It combines image features + OCR text features to classify memes using classical ML techniques.

This mini–project matches the exact description used for resumes and application forms.

🎯 Project Overview

Meme images contain both text and visual cues, so the system uses:

🖼 1. Image Feature Extraction

Pretrained ResNet50 (PyTorch)

Extracts a 2048-dimensional visual embedding

Works on CPU or GPU automatically

🔤 2. OCR Text Extraction

EasyOCR to read meme text

Cleans + processes text

Converts text to numerical features using TF-IDF

🔗 3. Multimodal Fusion

Image features + text features → concatenated → fed into classifier

🧠 4. Classification

Logistic Regression (scikit-learn)

Lightweight, interpretable, fast to train

Good for small-scale mini projects

🛠 Tech Stack

Python

PyTorch / torchvision

EasyOCR

scikit-learn

numpy / pandas

PIL

📦 Project Structure
offensive-meme-detector/
│
├── src/
│   ├── convert_jsonl_to_csv.py
│   ├── preprocess.py
│   ├── train.py
│   └── predict.py
│
├── data/          # labels.csv only (dataset excluded)
├── requirements.txt
├── .gitignore
└── README.md

📌 Setup & Installation

Install dependencies:

pip install -r requirements.txt

🚀 How to Run the Project
1️⃣ Preprocess the dataset

Extract image features + OCR text:

python src/preprocess.py --data-dir data --out-dir features

2️⃣ Train the model
python src/train.py


This creates:

model.pkl – trained classifier

vectorizer.pkl – TF-IDF text vectorizer

3️⃣ Predict on any meme image
python src/predict.py


Example result:

OCR Text: when you're feeling...
Prediction: NON-OFFENSIVE
Confidence: 77.7%

📁 Dataset

This project uses the Facebook Hateful Memes Dataset (Kaggle).
Images are not included in this repository due to size constraints.

✨ Highlights

✔ Multimodal AI (Image + Text)
✔ OCR-based text extraction
✔ Transfer learning with ResNet50
✔ Lightweight ML classifier
✔ Clean, modular code
✔ Perfect for resume + application submissions

🙋 About This Project

This mini-project was created to demonstrate:

Content moderation using AI

Prompt engineering & preprocessing concepts

Feature extraction from images and text

Training simple ML pipelines

Deployable inference script (predict.py)

It is compact, easy to run, and showcases practical AI skills.