import numpy as np
import matplotlib.pyplot as plt

theta = np.linspace(0, 60, 180)
theta1 = theta * np.pi / 180
k2 = np.cos(theta1) ** 2 - 0.35 * np.sin(theta1) ** 2
print(np.cos(30 * np.pi / 180) ** 2 - 0.35 * np.sin(30 * np.pi / 180) ** 2)
print(np.cos(45 * np.pi / 180) ** 2 - 0.35 * np.sin(45 * np.pi / 180) ** 2)
print(np.cos(60 * np.pi / 180) ** 2 - 0.35 * np.sin(60 * np.pi / 180) ** 2)

plt.figure()
plt.plot(theta, k2)
plt.show()