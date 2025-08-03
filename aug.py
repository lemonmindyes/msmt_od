import cv2
import numpy as np
from PIL import Image
from torchvision.transforms import functional as F
import matplotlib.pyplot as plt

# 1. 使用OpenCV读取图片
image_path = 'E:/1_5.png'  # 替换为你的图片路径
image_cv = cv2.imread(image_path)

# ===== 新增的HSV处理步骤 =====
# 转换为HSV色彩空间
hsv_image = cv2.cvtColor(image_cv, cv2.COLOR_BGR2HSV)

# 对V通道（亮度）进行直方图均衡化
hsv_image[:, :, 0] = cv2.equalizeHist(hsv_image[:, :, 0])

# 转换回BGR色彩空间
equalized_image = cv2.cvtColor(hsv_image, cv2.COLOR_HSV2BGR)
# 设置阈值
low = 128  # 根据需要设置阈值
high = 210

# 创建掩码，表示高于阈值的点
low_mask = equalized_image.max(axis=2) < low
high_mask = equalized_image.min(axis=2) > high

# 将高于阈值的点设置为白色
equalized_image[low_mask] = 0
equalized_image[high_mask] = 250

# 转换为RGB格式供后续显示和处理
equalized_rgb = cv2.cvtColor(equalized_image, cv2.COLOR_BGR2RGB)
# ========================

# 2. 转换为PIL图像（torchvision处理PIL格式）
image_pil = Image.fromarray(equalized_rgb)  # 使用均衡化后的图像

# 3. 分别应用不同的变换
# (a) 水平翻转
flipped_image = F.hflip(image_pil)

# (b) 亮度调整（brightness_factor > 1 变亮，< 1 变暗）
brightness_adjusted = F.adjust_brightness(flipped_image, brightness_factor=0.5)

# (c) 对比度调整（contrast_factor > 1 增强，< 1 减弱）
contrast_adjusted = F.adjust_contrast(brightness_adjusted, contrast_factor=1.2)

# (d) 饱和度调整（saturation_factor > 1 增强，< 1 减弱）
final_image = F.adjust_saturation(contrast_adjusted, saturation_factor=1.2)

# 4. 转换为numpy数组以便显示
images = {
    "Original": cv2.cvtColor(image_cv, cv2.COLOR_BGR2RGB),  # 原始图像（转RGB）
    "HSV Equalized": equalized_rgb,  # 新增的HSV均衡化结果
    "Flipped": np.array(flipped_image),
    "Brightness Adjusted": np.array(brightness_adjusted),
    "Contrast Adjusted": np.array(contrast_adjusted),
    "Final Result": np.array(final_image),
}

# 5. 使用matplotlib展示所有图像（水平排列）
plt.figure(figsize=(20, 4))  # 增大画布宽度以容纳6张图片

for i, (title, img) in enumerate(images.items(), 1):
    plt.subplot(1, 6, i)  # 改为1行6列
    plt.imshow(img)
    plt.title(title)
    plt.axis('off')

plt.tight_layout()
plt.show()