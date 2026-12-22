from pathlib import Path
import cv2, shutil, csv, hashlib

data = Path("v3")
for sub in ["images", "labels"]:
    for split in ["train", "val"]:
        shutil.copytree(Path("v2") / sub / split, data / sub / split)
with open("frames.csv", "w") as out:
    w = csv.writer(out)
    w.writerow(["group", "filename", "sha256"])
    for p in sorted(Path("india").glob("*.png")):
        if p.name == "131_00000007_rgb.png": continue
        seq = int(p.name.split("_")[0])
        if seq not in [106, 131, 149, 80, 148, 159, 160]:
            continue
        train = seq in [148, 159, 160]
        if train and seq == 160 and int(p.name.split("_")[1]) > 8:
            continue
        w.writerow(
            [
                "train" if train else "review",
                p.name,
                hashlib.sha256(p.read_bytes()).hexdigest(),
            ]
        )
        if train:
            im = cv2.imread(str(p))
            h, b = im.shape[:2]
            cv2.imwrite(
                str(data / "images/train" / (p.stem + ".jpg")),
                cv2.resize(
                    im, (1280, round(1280 * h / b)), interpolation=cv2.INTER_AREA
                ),
            )
            (data / "labels/train" / (p.stem + ".txt")).touch()
train = sorted((data / "images/train").glob("*.jpg"))
replay = [p for p in train if p.name.startswith("a")][::2]
(data / "train.txt").write_text("\n".join(str(p.resolve()) for p in train + replay))
(data / "data.yaml").write_text("train: train.txt\nval: images/val\nnames: [bump]\n")
print(len(train), len(replay))
