import os
import datetime

def rename_matched_image_label_pairs(images_folder, labels_folder):
    """
    重命名匹配的图像和标签文件对，使用统一的时间戳命名方案
    """
    # 获取两个文件夹中的文件列表
    image_files = os.listdir(images_folder)
    label_files = os.listdir(labels_folder)

    # 记录重命名计数
    rename_count = 0

    # 按相同文件名处理图片和标签
    for image_file in image_files:
        # 获取文件名（无扩展名）
        image_name, image_ext = os.path.splitext(image_file)

        # 在标签文件夹中查找对应的标签文件
        for label_file in label_files:
            label_name, label_ext = os.path.splitext(label_file)

            # 如果文件名相同，重命名图片和标签
            if image_name == label_name:
                # 生成基于时间戳的唯一文件名
                timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")
                new_name = f"extinguisher_{timestamp}"

                # 构建旧文件和新文件的完整路径
                old_image_path = os.path.join(images_folder, image_file)
                old_label_path = os.path.join(labels_folder, label_file)
                new_image_path = os.path.join(images_folder, new_name + image_ext)
                new_label_path = os.path.join(labels_folder, new_name + label_ext)

                # 重命名文件
                os.rename(old_image_path, new_image_path)
                os.rename(old_label_path, new_label_path)

                print(f"已重命名: {image_file} 和 {label_file} 为 {new_name + image_ext} 和 {new_name + label_ext}")
                rename_count += 1

    print(f"所有匹配的图片和标签文件已重命名。共处理了 {rename_count} 对文件")


# 定义原图片和标签文件夹路径
images_folder_path = '/mnt/caohui/high1/raw/images'  # 替换为实际路径
labels_folder_path = '/mnt/caohui/high1/raw/labels'  # 替换为实际路径

# 执行重命名操作
if __name__ == "__main__":
    rename_matched_image_label_pairs(images_folder_path, labels_folder_path)