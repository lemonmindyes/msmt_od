import os

import cv2
from tqdm import tqdm


if __name__ == '__main__':
    # img_name = os.listdir("E:\images")
    # for name in tqdm(img_name[432+1265+3279:]):
    #     print(name)
    #     img = cv2.imread(f'E:\images\\{name}')
    #
    #     img = cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
    #
    #     cv2.imwrite(f'E:\images_preprocess\\{name}', img)


    # 加载图像
    img_name = os.listdir('E:/preprocess_img_1')
    for name in tqdm(img_name):
        image_path = f'E:/preprocess_img_1/{name}'  # 替换为你的图像路径
        image = cv2.imread(image_path)

        hsv_image = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        # 对亮度通道进行直方图均值化
        hsv_image[:, :, 0] = cv2.equalizeHist(hsv_image[:, :, 0])

        # 将图像从YUV转换回BGR色彩空间
        image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)

        # 设置阈值
        low = 128  # 根据需要设置阈值
        high = 210

        # 创建掩码，表示高于阈值的点
        low_mask = image.max(axis=2) < low
        high_mask = image.min(axis=2) > high

        # 将高于阈值的点设置为白色
        image[low_mask] = 0
        image[high_mask] = 250

        # 保存或显示处理后的图像
        cv2.imwrite(f'E:/preprocess_img_2/{name}', image)  # 替换为你想保存的路径
