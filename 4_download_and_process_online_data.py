import pandas as pd
import os

print("--- DOWNLOADING PRE-COMPUTED ONLINE DATASET ---")
url = "https://raw.githubusercontent.com/HTAnh2003/Classification-of-Human-Postures-Sitting-Standing-Lying/master/train_3label.csv"

print(f"Downloading from: {url}")
df = pd.read_csv(url)

# The online dataset has 66 feature columns (x, y for 33 landmarks) and a 'label' column.
# Label mapping: 0=Standing, 1=Sitting, 2=Sleeping/Laying
label_map = {0: "Standing", 1: "Sitting", 2: "Sleeping"}

# Move 'label' to 'class' as the first column
classes = df['label'].map(label_map)
df.drop('label', axis=1, inplace=True)
df.insert(0, 'class', classes)

# Name the columns to x1, y1, x2, y2, etc.
num_coords = 33
landmarks_cols = []
for val in range(1, num_coords + 1):
    landmarks_cols += [f'x{val}', f'y{val}']
df.columns = ['class'] + landmarks_cols

df.to_csv('dataset.csv', index=False)
print(f"SUCCESS: Downloaded online dataset and saved {len(df)} poses to dataset.csv!")
