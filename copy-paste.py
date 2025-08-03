import cv2


def show(img_path, label_path):
    img = cv2.imread(img_path)
    height, width, channels = img.shape

    with open(label_path, "r", encoding="utf-8") as f:
        label = [list(map(float, v.strip().split())) for v in f.readlines()]

    x_center, y_center, img_width, img_height = label[1][1] * width, label[1][2] * height, label[1][3] * width, label[1][4] * height
    x_min = int(x_center - img_width / 2)
    y_min = int(y_center - img_height / 2)
    x_max = int(x_min + img_width)
    y_max = int(y_min + img_height)
    qx1 = img[y_min:y_max, x_min:x_max].copy()
    cv2.imwrite('result/qx1.jpg', qx1)

    x_center, y_center, img_width, img_height = label[2][1] * width, label[2][2] * height, label[2][3] * width, \
                                                label[2][4] * height
    x_min = int(x_center - img_width / 2)
    y_min = int(y_center - img_height / 2)
    x_max = int(x_min + img_width)
    y_max = int(y_min + img_height)
    qx2 = img[y_min:y_max, x_min:x_max].copy()
    print(qx2.shape, x_min, y_min, x_max, y_max)
    cv2.imwrite('result/qx2.jpg', qx2)

    for v in label:
        x_center, y_center, img_width, img_height = v[1]*width, v[2]*height, v[3]*width, v[4]*height
        x_min = int(x_center - img_width/2)
        y_min = int(y_center - img_height/2)
        x_max = int(x_min + img_width)
        y_max = int(y_min + img_height)
        cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 0, 255), 2)
    img[1000: 1014, 110: 122] = qx1
    img[1700: 1727, 132: 152] = qx2
    cv2.rectangle(img, (110, 1000), (122, 1014), (255, 0, 0), 2)
    cv2.rectangle(img, (132, 1700), (152, 1727), (255, 0, 0), 2)
    # cv2.
    # print(qx.shape, img[1000: 1014, 110: 122].shape)

    cv2.imwrite('result/show.jpg', img)


if __name__ == '__main__':
    show("./datasets/images/train/1_5.jpg", "./datasets/labels/train/1_5.txt")