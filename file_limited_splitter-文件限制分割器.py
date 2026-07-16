# file_limited_splitter-文件限制分割器.py
"""
功能说明：
该脚本用于将源文件夹中的文件分割成多个目标文件夹，每个目标文件夹最多包含指定数量的文件。
最多创建指定数量的目标文件夹，超出处理能力的文件将被跳过。适用于需要限制单个文件夹文件数量的场景。

处理流程：
1. 获取源文件夹中的所有文件
2. 创建指定数量的目标文件夹
3. 创建编号为1,2,3...的目标文件夹
4. 按顺序将文件分配到目标文件夹中
5. 每个文件夹最多容纳指定数量的文件
6. 超出处理能力的文件将被跳过并记录

参数说明：
- source_folder: 源文件夹路径
- max_files_per_folder: 每个目标文件夹的最大文件数（默认500）
- num_folders: 需要创建的目标文件夹数量（默认4）

使用场景：
- 当需要将大量文件分散到多个文件夹中时
- 当需要限制单个文件夹的文件数量时
- 当只需要处理部分文件时
"""

import os
import shutil
import math

def split_files_into_folders(source_folder, max_files_per_folder, num_folders):
    """
    将源文件夹中的文件分割到多个目标文件夹中，每个文件夹最多包含指定数量的文件
    
    参数:
        source_folder: 源文件夹路径
        max_files_per_folder: 每个目标文件夹的最大文件数
        num_folders: 需要创建的目标文件夹数量
    """
    try:
        # 获取源文件夹中的所有文件
        files = [f for f in os.listdir(source_folder) if os.path.isfile(os.path.join(source_folder, f))]
        total_files = len(files)
        print(f"总文件数: {total_files}")

        # 计算最大可处理的文件数
        max_processable_files = num_folders * max_files_per_folder
        if total_files > max_processable_files:
            print(f"文件数超过 {max_processable_files}，只处理前 {max_processable_files} 个文件。")
        else:
            print(f"将处理所有 {total_files} 个文件。")

        # 创建目标文件夹（命名为1, 2, 3...）
        destination_folders = []
        for i in range(1, num_folders + 1):
            folder_path = os.path.join(source_folder, str(i))
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)
            destination_folders.append(folder_path)
            print(f"已创建目标文件夹: {folder_path}")
        
        # 分配文件到目标文件夹
        for i, file in enumerate(files):
            # 只处理前 num_folders * max_files_per_folder 个文件
            if i < num_folders * max_files_per_folder:
                # 计算文件应放入的文件夹索引
                dest_folder = destination_folders[i // max_files_per_folder]
                src_path = os.path.join(source_folder, file)
                dest_path = os.path.join(dest_folder, file)
                shutil.move(src_path, dest_path)
                print(f"已移动：{file} 到 {dest_folder}")
            else:
                print(f"跳过文件（超出处理限制）：{file}")

        print("文件分割完成。")
        
    except Exception as e:
        print(f"发生错误: {e}")

# 示例用法
if __name__ == "__main__":
    # 源文件夹路径（包含要分割的文件）
    source_folder = r'/mnt/tmpdatasets/吸烟视频/imgs'
    max_files_per_folder = 290  #每个文件夹最多max_files_per_folder个文件
    num_folders = 6               #创建num_folders个目标文件夹
    # 执行文件分割操作（使用自定义参数）
    split_files_into_folders(
        source_folder=source_folder,
        max_files_per_folder=max_files_per_folder,  
        num_folders=num_folders              
    )