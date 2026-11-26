import os, csv

base = r"CropShield Data\dataset_classification"
splits = ["train", "val", "test"]
classes = sorted(os.listdir(os.path.join(base, "train")))

with open("class_distribution.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["class"] + splits + ["total"])
    for c in classes:
        counts = [len(os.listdir(os.path.join(base, s, c))) for s in splits]
        w.writerow([c] + counts + [sum(counts)])

print("wrote class_distribution.csv")