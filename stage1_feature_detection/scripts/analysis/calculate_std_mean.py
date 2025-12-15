import numpy as np
import os

# 文件夹路径
folder_path = 'data/neighbor/annotation_coronal.json'

# 获取文件夹中的所有文件名
file_names = [f for f in os.listdir(folder_path) if f.endswith('.npy')]

# 初始化列表来存储所有图像数组
all_images = []

# 遍历文件并加载数据
for file_name in file_names:
    file_path = os.path.join(folder_path, file_name)
    image_array = np.load(file_path)
    all_images.append(image_array.flatten())

# 将所有图像数组合并到一个数组中
all_images = np.concatenate(all_images, axis=0)

# 计算均值和标准差
mean = np.mean(all_images)
std = np.std(all_images)

print(f'Mean: {mean}')
print(f'Std: {std}')