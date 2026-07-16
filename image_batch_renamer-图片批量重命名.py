# image_batch_renamer-图片批量重命名.py
"""
功能说明：
本脚本用于批量重命名图片文件并保存到指定目录：
1. 遍历输入文件夹中的所有图片文件（支持常见图片格式）
2. 为每个文件生成唯一的新文件名（基于时间戳或UUID）
3. 保留原始文件扩展名
4. 将文件复制到输出目录并应用新命名规则
5. 支持自定义前缀和命名方式选择（时间戳/UUID）
"""

import os
import uuid
from datetime import datetime
from shutil import copy2

def rename_images(input_folder, output_folder, prefix, use_timestamp=True):
    """
    批量重命名图片文件并保存到新目录
    
    参数:
        input_folder: 输入图片文件夹路径
        output_folder: 输出图片文件夹路径
        prefix: 新文件名的前缀
        use_timestamp: 是否使用时间戳作为唯一标识（True=时间戳，False=UUID）
    """
    # 验证输入目录是否存在
    if not os.path.exists(input_folder):
        print("错误：输入路径不存在！")
        return
    
    # 创建输出目录（如果不存在）
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"已创建输出目录: {output_folder}")

    # 支持的图片格式列表
    supported_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.tiff')
    
    # 遍历输入文件夹中的所有文件
    for filename in os.listdir(input_folder):
        # 检查文件是否为支持的图片格式
        if filename.lower().endswith(supported_extensions):
            # 获取原始文件扩展名
            file_extension = os.path.splitext(filename)[1]
            
            # 根据参数选择命名方式
            if use_timestamp:
                # 使用当前时间戳（精确到微秒）作为唯一标识
                unique_suffix = datetime.now().strftime("%Y%m%d%H%M%S%f")
            else:
                # 使用UUID作为唯一标识
                unique_suffix = str(uuid.uuid4())
            
            # 构建新文件名（保留原始扩展名）
            new_filename = f"{prefix}_{unique_suffix}{file_extension}"
            
            # 构建完整的文件路径
            old_file_path = os.path.join(input_folder, filename)
            new_file_path = os.path.join(output_folder, new_filename)
            
            # 复制文件到输出目录并重命名
            copy2(old_file_path, new_file_path)
            print(f"已处理: {filename} -> {new_filename}")

# 使用示例
input_folder = "/mnt/leiyongning/imgs/新建文件夹"  # 输入文件夹路径
output_folder = "/mnt/leiyongning/imgs/新建文件夹/1"  # 输出文件夹路径
prefix = "labor"  # 文件名前缀
rename_images(input_folder, output_folder, prefix, use_timestamp=False)  # False表示使用UUID，True表示使用时间戳
