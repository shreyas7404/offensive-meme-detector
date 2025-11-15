import json
import pandas as pd

jsonl_path = "data/train.jsonl"
output_csv = "data/labels.csv"

rows = []
with open(jsonl_path, "r") as f:
    for line in f:
        item = json.loads(line)
        rows.append([item["img"], item["label"]])  # img filename + 0/1 label

df = pd.DataFrame(rows, columns=["filename", "label"])
df.to_csv(output_csv, index=False)

print("labels.csv created successfully!")
