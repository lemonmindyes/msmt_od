import numpy as np
import matplotlib.pyplot as plt

mixup = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
pretrain_map50 = np.array([0.887, 0.895, 0.864, 0.889, 0.859, 0.868, 0.865, 0.867, 0.867, 0.864, 0.862])
nopretrain_map50 = np.array([0.836, 0.847, 0.824, 0.825, 0.833, 0.83, 0.827, 0.836, 0.798, 0.816, 0.83])

plt.figure()

# 折线图
plt.plot(mixup, pretrain_map50, label='transfer learning', c='#4184f3')
plt.plot(mixup[:len(nopretrain_map50)], nopretrain_map50, label='no transfer learning', color='#DA4336')

# 在每个点上添加正方形标记
plt.scatter(mixup, pretrain_map50, marker='s', color='#4184f3')
plt.scatter(mixup[:len(nopretrain_map50)], nopretrain_map50, marker='^', color='#DA4336')

# 添加图例及标签
plt.legend()
plt.xlabel('Mixup')
plt.ylabel('mAP50(B)')
# plt.title('不同 mixup 强度下目标检测 mAP50(B) 随训练轮次的变化')

plt.tight_layout()
plt.savefig('mixup对结果的影响.png', bbox_inches='tight', dpi=500)  # dpi 可调整清晰度
plt.show()
