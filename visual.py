import cv2


def show(img_path, label_path):
    img = cv2.imread(img_path)
    height, width, channels = img.shape

    with open(label_path, "r", encoding="utf-8") as f:
        label = [list(map(float, v.strip().split())) for v in f.readlines()]

    for v in label:
        x_center, y_center, img_width, img_height = v[1]*width, v[2]*height, v[3]*width, v[4]*height
        # print(x_center, y_center, img_width, img_height)
        x_min = int(x_center - img_width/2)
        y_min = int(y_center - img_height/2)
        x_max = int(x_min + img_width)
        y_max = int(y_min + img_height)
        print(x_min, y_min, x_max, y_max)
        if v[0] == 0:
            cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
        else:
            cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

    cv2.imwrite('result/show.jpg', img[:, 50: 250])


if __name__ == '__main__':
    show("./datasets/images/train/73_4.jpg", "./datasets/labels/train/73_4.txt")
