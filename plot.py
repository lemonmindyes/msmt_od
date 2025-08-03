import os


import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

plt.rcParams['font.family'] = 'Times New Roman'
# plt.rcParams['font.size'] = 10.5  # 设置为五号字

img_name = [v.split('.')[0] for v in os.listdir('./datasets/labels/train')]
mt_pixel = []
ms_pixel = []
mt_new_pixel = []
ms_new_pixel = []
total_pixel_num = 0
mt_num = 0
mt_new_num = 0
ms_num = 0
ms_new_num = 0

for name in tqdm(img_name):
    img = cv2.imread(f'./datasets/images/train/{name}.jpg')
    total_pixel = img.shape[0] * img.shape[1]
    total_pixel_num += total_pixel
    with open(f'./datasets/labels/train/{name}.txt', 'r', encoding = 'utf-8') as f:
        for line in f:
            xy = line.strip().split(' ')[1:]
            label = int(line.strip().split(' ')[0])
            x_center, y_center = float(xy[0]), float(xy[1])
            img_width, img_height = float(xy[2]), float(xy[3])
            x_min = float(x_center - img_width / 2) * img.shape[1]
            y_min = float(y_center - img_height / 2) * img.shape[0]
            x_max = float(x_center + img_width / 2) * img.shape[1]
            y_max = float(y_center + img_height / 2) * img.shape[0]
            if label == 0:
                mt_pixel.append(((x_max - x_min) * (y_max - y_min)))
                mt_num += 1
            else:
                ms_pixel.append(((x_max - x_min) * (y_max - y_min)))
                ms_num += 1

            if np.random.random() < 0.5:
                mt_pixel_rate = sum(mt_pixel) + sum(mt_new_pixel)
                ms_pixel_rate = sum(ms_pixel) + sum(ms_new_pixel)
                total_num = mt_pixel_rate + ms_pixel_rate
                label = np.random.choice([0, 1], p = [1 - mt_pixel_rate / total_num, 1 - ms_pixel_rate / total_num])
                if label == 0:
                    mt_new_pixel.append(((x_max - x_min) * (y_max - y_min)))
                    mt_new_num += 1
                else:
                    ms_new_pixel.append(((x_max - x_min) * (y_max - y_min)))
                    ms_new_num += 1

print(total_pixel_num)
print(sum(mt_pixel) / total_pixel_num, sum(mt_new_pixel) / total_pixel_num, sum(ms_pixel)/ total_pixel_num, sum(ms_new_pixel)/ total_pixel_num)
print(mt_num, mt_new_num, ms_num, ms_new_num)
# 在print之后修改绘图部分如下：

plt.figure(figsize=(10, 6))  # 调整画布尺寸
# plt.style.use('ggplot')      # 使用更现代的样式

# 自定义颜色方案（现代渐变色）
colors = ['#2E86C1', '#5DADE2', '#E74C3C', '#F1948A']

# 调整柱状图参数
bars = plt.bar(
    [0, 0.6, 1.2, 1.8],
    # [sum(mt_pixel)/total_pixel_num,
    #  sum(mt_pixel + mt_new_pixel)/total_pixel_num,
    #  sum(ms_pixel)/total_pixel_num,
    #  sum(ms_pixel + ms_new_pixel)/total_pixel_num],
    [mt_num,
     mt_num + mt_new_num,
     ms_num,
     ms_num + ms_new_num
     ],
    color=colors,
    width=0.5,                # 加宽柱子
    edgecolor='black',        # 添加边框
    linewidth=1.2
)

# 添加数据标签
for bar in bars:
    height = bar.get_height()
    print(height)
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height}',
             ha='center', va='bottom',
             fontsize=12, fontweight='bold')

# 坐标轴美化
plt.xticks([0, 0.6, 1.2, 1.8],
           ['fiber tufts (Original)', 'fiber tufts (Augmented)',
            'fiber fibrils (Original)', 'fiber fibrils (Augmented)'])
plt.yticks()
plt.ylabel('Number of defects')
plt.xlabel('Defect Category')

# 添加标题
# plt.title('Defect Pixel Distribution Before and After Augmentation',
#           fontsize=16, pad=20, fontweight='bold')

# 网格线调整
# plt.grid(axis='y', linestyle='--', alpha=0.7)

# 边框控制
ax = plt.gca()
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1.5)
ax.spines['bottom'].set_linewidth(1.5)

# 添加图例
# legend_labels = ['Original', 'Augmented']
handles = [plt.Rectangle((0,0),1,1, fc=colors[0], ec='black'),
           plt.Rectangle((0,0),1,1, fc=colors[1], ec='black')]
# plt.legend(handles, legend_labels,
#            loc='upper right', fontsize=12)

# 调整边距
plt.tight_layout()

# 保存高清图片
plt.savefig('defect_distribution.png', dpi=500, bbox_inches='tight')

plt.show()