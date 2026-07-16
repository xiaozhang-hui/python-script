# ImageLabelMatcher.py - 图片标签匹配器.py
import shutil
import os
from typing import Dict, List
from tqdm import tqdm

def get_image_filenames(image_dir: str) -> Dict[str, str]:
    """
    获取图片目录中所有图片的文件名映射（不带扩展名:原始文件名）
    
    功能说明：
    1. 遍历指定图片目录中的所有文件
    2. 提取文件名（去除扩展名）作为键
    3. 保存原始文件名作为值
    4. 返回文件名映射字典
    
    参数：
        image_dir: 图片目录路径
        
    返回：
        包含文件名映射的字典 {文件名(无扩展名): 原始文件名}
    """
    filenames = sorted(os.listdir(image_dir))
    image_dict = {}
    for filename in tqdm(filenames, desc="读取图片文件"):
        name = os.path.splitext(filename)[0]  # 分离文件名和扩展名
        image_dict[name] = filename  # 保存原始文件名
    return image_dict

def get_label_filenames(label_dir: str) -> Dict[str, str]:
    """
    获取标签目录中所有标签文件的文件名映射（不带扩展名:原始文件名）
    
    功能说明：
    1. 遍历指定标签目录中的所有文件
    2. 只处理.txt格式的标签文件
    3. 提取文件名（去除.txt扩展名）作为键
    4. 保存原始文件名作为值
    5. 返回文件名映射字典
    
    参数：
        label_dir: 标签目录路径
        
    返回：
        包含文件名映射的字典 {文件名(无扩展名): 原始文件名}
    """
    filenames = sorted(os.listdir(label_dir))
    label_dict = {}
    for filename in tqdm(filenames, desc="读取标签文件"):
        if filename.endswith('.txt'):  # 只处理.txt文件
            name = os.path.splitext(filename)[0]  # 移除.txt扩展名
            label_dict[name] = filename  # 保存原始文件名
    return label_dict

def move_unmatched_files(file_dict: Dict[str, str], src_dir: str, dst_dir: str):
    """
    将不匹配的文件从源目录移动到目标目录
    
    功能说明：
    1. 自动创建目标目录（如果不存在）
    2. 遍历文件字典中的所有文件
    3. 将文件从源目录移动到目标目录
    4. 处理移动过程中可能出现的异常
    
    参数：
        file_dict: 文件名映射字典 {文件名(无扩展名): 原始文件名}
        src_dir: 源目录路径
        dst_dir: 目标目录路径
    """
    os.makedirs(dst_dir, exist_ok=True)  # 确保目标目录存在
    
    for name, filename in tqdm(file_dict.items(), desc="移动文件"):
        try:
            src_path = os.path.join(src_dir, filename)
            dst_path = os.path.join(dst_dir, filename)
            shutil.move(src_path, dst_path)
        except Exception as e:
            print(f"移动文件 {filename} 时出错: {str(e)}")

def main():
    """
    主函数：执行图片与标签文件的匹配和移动操作
    
    功能说明：
    1. 设置硬编码的图片目录、标签目录和输出目录
    2. 创建用于存放不匹配文件的子目录结构：
       unmatched_files/
           labels/  # 存放不匹配的标签文件
           images/  # 存放不匹配的图片文件
    3. 获取图片和标签文件的文件名映射
    4. 找出匹配的文件名（图片和标签都存在的文件）
    5. 识别不匹配的文件：
       - 有标签但无图片的文件
       - 有图片但无标签的文件
    6. 将不匹配的文件移动到对应的子目录
    7. 输出处理结果和文件位置信息
    """
    # 硬编码路径
    image_dir = "/mnt/datasets/cvat_dataset/Pubilc_smoke_fire/smoke_fire_08"      # 替换为你的图片目录
    label_dir = "/mnt/caohui/labels"      # 替换为你的标签目录
    unmatched_dir = "/mnt/caohui"  # 指定移动目标目录
    
    # 创建子目录
    unmatched_label_dir = os.path.join(unmatched_dir, "labels")
    unmatched_image_dir = os.path.join(unmatched_dir, "images")
    
    # 获取文件名映射
    image_dict = get_image_filenames(image_dir)
    label_dict = get_label_filenames(label_dir)
    
    # 找出匹配的文件
    common_files = set(image_dict.keys()) & set(label_dict.keys())
    
    # 找出不匹配的文件
    unmatched_labels = {name: label_dict[name] for name in set(label_dict.keys()) - common_files}
    unmatched_images = {name: image_dict[name] for name in set(image_dict.keys()) - common_files}
    
    if unmatched_labels:
        print("\n发现不匹配的标签文件，开始移动")
        print(f'需要移动的标签数量: {len(unmatched_labels)}')
        print(f"没有对应图片的标签: {sorted(unmatched_labels.keys())}")
        
        # 移动不匹配的标签文件
        move_unmatched_files(unmatched_labels, label_dir, unmatched_label_dir)
    
    if unmatched_images:
        print("\n发现不匹配的图片文件，开始移动")
        print(f'需要移动的图片数量: {len(unmatched_images)}')
        print(f"没有对应标签的图片: {sorted(unmatched_images.keys())}")
        
        # 移动不匹配的图片文件
        move_unmatched_files(unmatched_images, image_dir, unmatched_image_dir)
    
    print("\n文件匹配与移动完成！")
    print(f"不匹配的标签文件已移动到: {unmatched_label_dir}")
    print(f"不匹配的图片文件已移动到: {unmatched_image_dir}")

if __name__ == "__main__":
    main()
