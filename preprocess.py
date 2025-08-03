import json
import os
import shutil

import cv2
import numpy as np
from tqdm import tqdm


def train_test_split(img_path, label_path, test_split=0.2):
    """
    读取path里面的文件将其分为训练集和测试集
    """

    name = [v.split(".")[0] for v in os.listdir(label_path)]
    test_idx = np.random.choice(range(len(name)), size=int(test_split * len(name)), replace=False)

    test_idx = [name[i] for i in test_idx]
    train_idx = [name[i] for i in range(len(name)) if name[i] not in test_idx]

    os.makedirs("./datasets/images/train", exist_ok=True)
    os.makedirs("./datasets/images/test", exist_ok=True)
    os.makedirs("./datasets/labels/train", exist_ok=True)
    os.makedirs("./datasets/labels/test", exist_ok=True)

    for i in range(len(train_idx)):
        source_img_path = os.path.join(img_path, f"{train_idx[i]}.jpg")
        target_img_path = os.path.join("./datasets/images/train", f"{train_idx[i]}.jpg")
        source_label_path = os.path.join(label_path, f"{train_idx[i]}.json")
        target_label_path = os.path.join("./datasets/labels/train", f"{train_idx[i]}.json")

        shutil.copy(source_img_path, target_img_path)
        shutil.copy(source_label_path, target_label_path)

    for i in range(len(test_idx)):
        source_img_path = os.path.join(img_path, f"{test_idx[i]}.jpg")
        target_img_path = os.path.join("./datasets/images/test", f"{test_idx[i]}.jpg")
        source_label_path = os.path.join(label_path, f"{test_idx[i]}.json")
        target_label_path = os.path.join("./datasets/labels/test", f"{test_idx[i]}.json")

        shutil.copy(source_img_path, target_img_path)
        shutil.copy(source_label_path, target_label_path)


def labelmejson2txt(label_path, img_list):

    if not os.path.exists(label_path):
        return

    with open(label_path) as f1:
        label = json.load(f1)

        for v in label["shapes"]:
            x_min, y_min = v["points"][0]
            x_max, y_max = v["points"][1]

            if 1000 < (x_min + x_max) / 2 < 1300:
                x_min, x_max = x_min - 1000, x_max - 1000
                x_center = (x_min + x_max) / 2 / 300
                y_center = (y_min + y_max) / 2 / 2000
                width = (x_max - x_min) / 300
                height = (y_max - y_min) / 2000

                cv2.imwrite(f"./images/{label_path.split('/')[-1].split('.')[0]}_1.jpg", img_list[0])
                with open(f"./labels/{label_path.split('/')[-1].split('.')[0]}_1.txt", "a", encoding="utf-8") as f:
                    if v["label"] == "maotuan":
                        f.write(" ".join(["0", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                    else:
                        f.write(" ".join(["1", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                continue

            elif 2100 < (x_min + x_max) / 2 < 2500:
                x_min, x_max = x_min - 2100, x_max - 2100
                x_center = (x_min + x_max) / 2 / 400
                y_center = (y_min + y_max) / 2 / 2000
                width = (x_max - x_min) / 400
                height = (y_max - y_min) / 2000

                cv2.imwrite(f"./images/{label_path.split('/')[-1].split('.')[0]}_2.jpg", img_list[1])
                with open(f"./labels/{label_path.split('/')[-1].split('.')[0]}_2.txt", "a", encoding="utf-8") as f:
                    if v["label"] == "maotuan":
                        f.write(" ".join(["0", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                    else:
                        f.write(" ".join(["1", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                continue

            elif 4800 < (x_min + x_max) / 2 < 5100:
                x_min, x_max = x_min - 4800, x_max - 4800
                x_center = (x_min + x_max) / 2 / 300
                y_center = (y_min + y_max) / 2 / 2000
                width = (x_max - x_min) / 300
                height = (y_max - y_min) / 2000

                cv2.imwrite(f"./images/{label_path.split('/')[-1].split('.')[0]}_3.jpg", img_list[2])
                with open(f"./labels/{label_path.split('/')[-1].split('.')[0]}_3.txt", "a", encoding="utf-8") as f:
                    if v["label"] == "maotuan":
                        f.write(" ".join(["0", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                    else:
                        f.write(" ".join(["1", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                continue

            elif 6100 < (x_min + x_max) / 2 < 6400:
                x_min, x_max = x_min - 6100, x_max - 6100
                x_center = (x_min + x_max) / 2 / 300
                y_center = (y_min + y_max) / 2 / 2000
                width = (x_max - x_min) / 300
                height = (y_max - y_min) / 2000

                cv2.imwrite(f"./images/{label_path.split('/')[-1].split('.')[0]}_4.jpg", img_list[3])
                with open(f"./labels/{label_path.split('/')[-1].split('.')[0]}_4.txt", "a", encoding="utf-8") as f:
                    if v["label"] == "maotuan":
                        f.write(" ".join(["0", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                    else:
                        f.write(" ".join(["1", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                continue

            elif 7700 < (x_min + x_max) / 2 < 7900:
                x_min, x_max = x_min - 7700, x_max - 7700
                x_center = (x_min + x_max) / 2 / 200
                y_center = (y_min + y_max) / 2 / 2000
                width = (x_max - x_min) / 200
                height = (y_max - y_min) / 2000

                cv2.imwrite(f"./images/{label_path.split('/')[-1].split('.')[0]}_5.jpg", img_list[4])
                with open(f"./labels/{label_path.split('/')[-1].split('.')[0]}_5.txt", "a", encoding="utf-8") as f:
                    if v["label"] == "maotuan":
                        f.write(" ".join(["0", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                    else:
                        f.write(" ".join(["1", str(x_center), str(y_center), str(width), str(height)]) + "\n")
                continue


def split_img(img_path):
    name = [v.split(".")[0] for v in os.listdir(img_path)]

    for n in tqdm(name):
        img = cv2.imread(os.path.join(img_path, f"{n}.jpg"))
        img_1 = img[:, 1000:1300]
        img_2 = img[:, 2100:2500]
        img_3 = img[:, 4800:5100]
        img_4 = img[:, 6100:6400]
        img_5 = img[:, 7700:7900]

        labelmejson2txt("./datasets/labels/" + img_path.split("/")[-1] + "/" + f"{n}.json",
                        [img_1, img_2, img_3, img_4, img_5])


if __name__ == '__main__':
    # 划分训练集和测试集
    # train_test_split(img_path="E:\preprocess_img_1", label_path="E:\缺陷标注", test_split=0.1)

    # 分割图片
    split_img(img_path="./datasets/images/test")