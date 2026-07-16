import os
import shutil
from pathlib import Path

def move_labels_into_image_folders(images_root_dir, labels_root_dir):
    """
    将标签文件移动到对应的图片文件夹内
    
    参数:
    images_root_dir: 包含多个图片文件夹的根目录
    labels_root_dir: 包含所有标签文件的目录
    """
    
    # 支持的图片扩展名
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
    
    # 遍历图片根目录下的所有文件夹
    for folder_name in os.listdir(images_root_dir):
        images_folder_path = os.path.join(images_root_dir, folder_name)
        
        # 确保这是一个目录
        if not os.path.isdir(images_folder_path):
            continue
        
        print(f"处理文件夹: {folder_name}")
        
        # 在图片文件夹内创建标签子文件夹
        labels_subfolder_path = os.path.join(images_folder_path, "labels")
        os.makedirs(labels_subfolder_path, exist_ok=True)
        
        # 统计信息
        images_count = 0
        labels_moved = 0
        
        # 遍历当前图片文件夹中的所有文件
        for image_file in os.listdir(images_folder_path):
            image_path = os.path.join(images_folder_path, image_file)
            
            # 检查是否是图片文件
            if os.path.isfile(image_path) and Path(image_file).suffix.lower() in image_extensions:
                images_count += 1
                
                # 获取图片文件名（不含扩展名）
                image_name = Path(image_file).stem
                
                # 在标签目录中查找对应的标签文件
                possible_label_extensions = ['.txt', '.json', '.xml', '.csv']
                label_found = False
                
                for ext in possible_label_extensions:
                    label_filename = image_name + ext
                    label_source_path = os.path.join(labels_root_dir, label_filename)
                    
                    if os.path.exists(label_source_path):
                        # 移动标签文件到图片文件夹内的labels子文件夹
                        label_dest_path = os.path.join(labels_subfolder_path, label_filename)
                        shutil.move(label_source_path, label_dest_path)
                        labels_moved += 1
                        label_found = True
                        print(f"  移动标签: {label_filename} -> {folder_name}/labels/")
                        break
                
                if not label_found:
                    print(f"  警告: 未找到图片 {image_file} 对应的标签文件")
        
        print(f"文件夹 {folder_name}: 图片数量 {images_count}, 标签移动 {labels_moved}\n")

# 使用示例
if __name__ == "__main__":
    images_root_dir = "/mnt/tmpdatasets/吸烟视频/imgs"
    labels_root_dir = "/mnt/tmpdatasets/吸烟视频/predict/labels"
    
    move_labels_into_image_folders(images_root_dir, labels_root_dir)