import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


epoch100_nopretrain_map = np.array(pd.read_csv('./runs/epoch100_nopretrain_yolov8n_coslr_mixup0.1/results.csv').loc[:, 'metrics/mAP50(B)'])
epoch100_map = np.array(pd.read_csv('./runs/epoch100_yolov8n_coslr_mixup0.1/results.csv').loc[:, 'metrics/mAP50(B)'])

plt.figure()
plt.plot(range(len(epoch100_nopretrain_map)), epoch100_nopretrain_map, c = 'orangered', label = 'no transfer learning')
plt.plot(range(len(epoch100_map)), epoch100_map, c = 'skyblue', label = 'transfer learning')
plt.xlabel('epoch')
plt.ylabel('mAP50')
plt.legend()
plt.savefig('迁移学习结果图.png', bbox_inches='tight', dpi=500)  # dpi 可调整清晰度
plt.show()

# epoch100_nopretrain_mixup00_map = np.array(pd.read_csv('./runs/epoch100_nopretrain_yolov8n_coslr_mixup0.0/results.csv').loc[:, 'metrics/mAP50(B)'])
# epoch100_nopretrain_mixup01_map = np.array(pd.read_csv('./runs/epoch100_nopretrain_yolov8n_coslr_mixup0.1/results.csv').loc[:, 'metrics/mAP50(B)'])
# epoch100_pretrain_mixup00_map = np.array(pd.read_csv('./runs/epoch100_yolov8n_coslr_mixup0.0/results.csv').loc[:, 'metrics/mAP50(B)'])
# epoch100_pretrain_mixup01_map = np.array(pd.read_csv('./runs/epoch100_yolov8n_coslr_mixup0.1/results.csv').loc[:, 'metrics/mAP50(B)'])
#
# plt.figure()
# plt.plot(range(len(epoch100_nopretrain_mixup00_map)), epoch100_nopretrain_mixup00_map, c = '#DA4336', label = 'no transfer learning mixup0.0')
# plt.plot(range(len(epoch100_nopretrain_mixup01_map)), epoch100_nopretrain_mixup01_map, c = '#4184f3', label = 'no transfer learning mixup0.1')
# plt.plot(range(len(epoch100_pretrain_mixup00_map)), epoch100_pretrain_mixup00_map, c = '#F3B300', label = 'transfer learning mixup0.0')
# plt.plot(range(len(epoch100_pretrain_mixup01_map)), epoch100_pretrain_mixup01_map, c = '#0E9C57', label = 'transfer learning mixup0.1')
# plt.xlabel('epoch')
# plt.ylabel('mAP50')
# plt.legend()
# plt.savefig('无迁移学习和迁移学习设置mixup的影响曲线.png', bbox_inches='tight', dpi=500)  # dpi 可调整清晰度
# plt.show()


# epoch100_nopretrain_mixup00_map = np.array(pd.read_csv('./runs/epoch100_nopretrain_yolov8n_coslr_mixup0.0/results.csv').loc[:, 'metrics/mAP50(B)'])
# epoch100_nopretrain_mixup01_map = np.array(pd.read_csv('./runs/epoch100_nopretrain_yolov8n_coslr_mixup0.1/results.csv').loc[:, 'metrics/mAP50(B)'])
# epoch100_nopretrain_mixup02_map = np.array(pd.read_csv('./runs/epoch100_nopretrain_yolov8n_coslr_mixup0.2/results.csv').loc[:, 'metrics/mAP50(B)'])
# epoch100_nopretrain_mixup04_map = np.array(pd.read_csv('./runs/epoch100_nopretrain_yolov8n_coslr_mixup0.4/results.csv').loc[:, 'metrics/mAP50(B)'])
# epoch100_nopretrain_mixup08_map = np.array(pd.read_csv('./runs/epoch100_nopretrain_yolov8n_coslr_mixup0.8/results.csv').loc[:, 'metrics/mAP50(B)'])
#
# plt.figure()
# plt.plot(range(len(epoch100_nopretrain_mixup00_map)), epoch100_nopretrain_mixup00_map, c = '#DA4336', label = 'no transfer learning mixup0.0', alpha = 0.2)
# plt.plot(range(len(epoch100_nopretrain_mixup01_map)), epoch100_nopretrain_mixup01_map, c = '#4184f3', label = 'no transfer learning mixup0.1', alpha = 0.9)
# plt.plot(range(len(epoch100_nopretrain_mixup02_map)), epoch100_nopretrain_mixup02_map, c = '#F3B300', label = 'no transfer learning mixup0.2', alpha = 0.2)
# plt.plot(range(len(epoch100_nopretrain_mixup04_map)), epoch100_nopretrain_mixup04_map, c = '#0E9C57', label = 'no transfer learning mixup0.4', alpha = 0.2)
# plt.plot(range(len(epoch100_nopretrain_mixup08_map)), epoch100_nopretrain_mixup08_map, label = 'no transfer learning mixup0.4', alpha = 0.5)
# plt.xlabel('epoch')
# plt.ylabel('mAP50')
# plt.legend()
# plt.savefig('无迁移学习和迁移学习设置mixup的影响曲线.png', bbox_inches='tight', dpi=300)  # dpi 可调整清晰度
# plt.show()