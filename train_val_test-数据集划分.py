import os
import random
import shutil

# 设置路径
base_dir = "/mnt/caohui/high"  # 基础目录

source_images_dir = os.path.join(base_dir, "images")  # 原始图像目录
source_labels_dir = os.path.join(base_dir, "labels")  # 原始标签目录


# 创建目标目录
for split in ['train', 'val', 'test']:
    for folder in ['images', 'labels']:
        os.makedirs(os.path.join(base_dir, split, folder), exist_ok=True)

# 获取所有图像文件名（不带扩展名）
image_files = [f.split('.')[0] for f in os.listdir(source_images_dir) 
               if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]

# 随机打乱文件列表
random.shuffle(image_files)

# 计算划分点
total_count = len(image_files)
train_count = int(total_count * 0.7)  # 70% 训练集
val_count = int(total_count * 0.2)    # 20% 验证集
# 剩余10%为测试集

# 划分文件
train_files = image_files[:train_count]
val_files = image_files[train_count:train_count+val_count]
test_files = image_files[train_count+val_count:]

# 复制文件到相应目录
def copy_files(file_list, split_name):
    for file_name in file_list:
        # 复制图像文件
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            src_img = os.path.join(source_images_dir, file_name + ext)
            if os.path.exists(src_img):
                dst_img = os.path.join(base_dir, split_name, 'images', file_name + ext)
                shutil.copy2(src_img, dst_img)
                break
        
        # 复制标签文件
        src_label = os.path.join(source_labels_dir, file_name + '.txt')
        if os.path.exists(src_label):
            dst_label = os.path.join(base_dir, split_name, 'labels', file_name + '.txt')
            shutil.copy2(src_label, dst_label)

# 执行复制
copy_files(train_files, 'train')
copy_files(val_files, 'val')
copy_files(test_files, 'test')

print(f"数据集划分完成:")
print(f"训练集: {len(train_files)} 个样本")
print(f"验证集: {len(val_files)} 个样本")
print(f"测试集: {len(test_files)} 个样本")