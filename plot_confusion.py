import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 1. 构造混淆矩阵数据
# cm = np.array([
#     [330,   4,  48],   # Predicted = maotuan
#     [  2,  66,  22],   # Predicted = maosi
#     [ 60,  28,   0]    # Predicted = background
# ])
cm = np.array([
    [346,   4,  31],   # Predicted = maotuan
    [  0,  75,  27],   # Predicted = maosi
    [ 46,  19,   0]    # Predicted = background
])

# 2. 定义类别标签顺序（True / Predicted）
labels = ['maotuan', 'maosi', 'background']

# 3. 绘图
plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,                # 在每个单元格显示数值
    fmt='d',                   # 整数格式
    cmap='Blues',              # 蓝色调
    cbar=True,                 # 显示 colorbar
    xticklabels=labels,        # x 轴：True 标签
    yticklabels=labels,         # y 轴：Predicted 标签
    annot_kws={                     # 设置注释文字属性
        'fontsize': 16,             # 注释数字字体大小
        'fontweight': 'bold'        # 可选：加粗
    }
)

# 4. 美化
plt.xlabel('True', fontsize=14)
plt.ylabel('Predicted', fontsize=14)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12, rotation=0)  # y 轴标签水平显示

plt.tight_layout()
plt.savefig('迁移学习混淆矩阵.png', bbox_inches='tight', dpi=500)  # dpi 可调整清晰度
plt.show()
