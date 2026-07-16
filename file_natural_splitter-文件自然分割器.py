# file_natural_splitter-文件自然分割器.py
"""
功能说明：
该脚本用于将指定文件夹中的文件按照自然顺序（即文件名中的数字按数值大小排序）分割成指定份数，
并移动到对应的子文件夹中。支持处理包含数字的文件名，确保数字按数值大小排序（如file1, file2,...,file10）。

处理流程：
1. 获取源文件夹中的所有文件，并按自然顺序排序（考虑文件名中的数字）
2. 计算每份文件的数量（尽量平均分配，多余的文件依次分配到前面的文件夹）
3. 创建指定数量的子文件夹（命名为01, 02, ..., 10等）
4. 将文件按顺序移动到对应的子文件夹中
5. 输出操作日志，包括移动的文件和错误信息

使用场景：
- 当需要将大量文件均匀分割成多个子文件夹时
- 当文件名包含数字且需要按数值大小排序时
- 批量处理数据集分割任务

参数说明：
- source_folder: 要分割的源文件夹路径
- num_parts: 分割的份数（必须≥1且≤文件总数）
"""

import os
import shutil
import re

def natural_sort_key(s):
    """
    自然排序键函数，确保数字按数值大小排序
    
    参数:
        s: 文件名字符串
        
    返回:
        排序键列表，其中数字部分转换为整数，非数字部分保持原样
    """
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', s)]

def split_files(source_folder, num_parts):
    """
    将源文件夹中的文件按照自然顺序分割成指定份数，并移动到相应的子文件夹中
    
    参数:
        source_folder: 源文件夹的路径
        num_parts: 分割的份数
        
    异常处理:
        - 当分割份数小于1时提示错误
        - 当分割份数超过文件总数时提示错误
        - 捕获并处理文件操作过程中的其他异常
    """
    try:
        # 获取源文件夹中的所有文件（排除子文件夹）
        files = [f for f in os.listdir(source_folder) if os.path.isfile(os.path.join(source_folder, f))]
        
        # 按自然顺序排序（考虑数字大小）
        files.sort(key=natural_sort_key)
        total_files = len(files)
        
        # 验证分割份数的有效性
        if num_parts < 1:
            print("错误：分割的份数必须大于或等于1。")
            return
        
        if num_parts > total_files:
            print(f"错误：分割的份数({num_parts})不能超过文件总数({total_files})。")
            return
        
        # 计算每部分的文件数量（向下取整）
        base_part_size = total_files // num_parts
        # 计算剩余文件数量（用于均匀分配）
        remainder = total_files % num_parts
        
        # 生成目标文件夹名称（格式：01, 02, ..., 10）
        destination_folders = [
            os.path.join(source_folder, f"{i+1:02d}") for i in range(num_parts)
        ]
        
        # 创建目标文件夹（如果不存在）
        for folder in destination_folders:
            if not os.path.exists(folder):
                os.makedirs(folder)
                print(f"已创建文件夹：{folder}")
        
        # 分配文件到目标文件夹
        start_index = 0
        for i in range(num_parts):
            # 计算当前文件夹应分配的文件数量（前remainder个文件夹多分配1个文件）
            current_part_size = base_part_size + (1 if i < remainder else 0)
            
            # 获取当前部分应分配的文件
            files_to_move = files[start_index:start_index + current_part_size]
            
            # 移动文件
            for file in files_to_move:
                file_path = os.path.join(source_folder, file)
                dest_path = os.path.join(destination_folders[i], file)
                shutil.move(file_path, dest_path)
                print(f"已移动：{file} → {destination_folders[i]}")
            
            start_index += current_part_size
        
        print(f"\n成功将{total_files}个文件分为{num_parts}份，并移动到各自的文件夹。")
        
    except Exception as e:
        print(f"发生错误: {e}")

# 示例用法
if __name__ == "__main__":
    # 源文件夹路径（包含要分割的文件）
    source_folder = r'/mnt/datasets/cvat_dataset/Public_excavator/新建文件夹'
    # 跳帧间隔（每25帧处理1帧）'
    
    # 设置分割的份数（例如2, 3, 4等）
    num_parts = 5
    
    # 执行文件分割操作
    split_files(source_folder, num_parts)
