# Duplicate_Image_Processor-重复图像处理器(多线程安全版本).py
import os
import shutil
from concurrent import futures
import threading


def find_all_raw_filtered_dirs(parent_dir):
    """
    递归查找所有包含 raw 和 filtered 文件夹的目录
    
    功能说明：
    1. 遍历指定父目录及其所有子目录
    2. 识别同时包含"raw"和"filtered"子目录的目录
    3. 为每个符合条件的目录生成唯一前缀（基于相对路径）
    4. 跳过特定的输出目录（all_background_images）
    5. 返回包含目录信息的字典列表
    
    参数：
    parent_dir: 要搜索的父目录路径
    
    返回：
    list: 包含目录信息的字典列表，每个字典包含：
        - root: 目录路径
        - prefix: 基于相对路径生成的唯一前缀
        - raw_path: raw子目录路径
        - filtered_path: filtered子目录路径
    """
    raw_filtered_dirs = []
    # 预编译分隔符替换，减少重复计算
    sep_replace = str.maketrans({os.sep: '_', '/': '_', '\\': '_'})
    # 预计算要跳过的路径部分
    skip_path = os.path.join(parent_dir, "all_background_images")
    
    # 使用列表推导式提高效率
    for root, dirs, _ in os.walk(parent_dir):
        # 跳过输出目录及其子目录
        if root.startswith(skip_path):
            dirs[:] = []  # 清空子目录列表，避免继续遍历
            continue
        
        # 检查当前目录是否包含 raw 和 filtered 文件夹
        if "raw" in dirs and "filtered" in dirs:
            raw_path = os.path.join(root, "raw")
            filtered_path = os.path.join(root, "filtered")
            
            # 获取相对于父目录的路径，用于生成唯一前缀
            rel_path = os.path.relpath(root, parent_dir)
            # 使用预编译的转换表提高性能
            prefix = rel_path.translate(sep_replace)
            
            raw_filtered_dirs.append({
                'root': root,
                'prefix': prefix,
                'raw_path': raw_path,
                'filtered_path': filtered_path
            })
    
    return raw_filtered_dirs


def process_directory(dir_info, unified_output_dir):
    """
    处理单个目录中的重复图像（多线程安全版本）
    
    功能说明：
    1. 比较raw和filtered文件夹中的文件
    2. 识别重复文件（两个文件夹中都存在的文件）
    3. 将不重复的文件移动到统一输出目录
    4. 为移动的文件添加前缀以避免命名冲突
    5. 使用多线程同时处理两个文件夹的移动操作
    
    参数：
    dir_info: 包含目录信息的字典
    unified_output_dir: 统一输出目录路径
    
    返回：
    tuple: (重复文件数量, 移动的文件数量)
    """
    folder_a = dir_info['filtered_path']
    folder_b = dir_info['raw_path']
    prefix = dir_info['prefix']
    
    # 使用集合操作快速找出重复和独有文件
    try:
        # 使用列表推导式获取文件列表，更高效
        with os.scandir(folder_a) as entries:
            files_a = {entry.name for entry in entries if entry.is_file()}
        with os.scandir(folder_b) as entries:
            files_b = {entry.name for entry in entries if entry.is_file()}
    except FileNotFoundError:
        print(f"目录不存在: {dir_info['root']}")
        return 0, 0
    
    # 找出重复的文件和各自独有的文件
    duplicate_files = files_a & files_b
    unique_a = files_a - duplicate_files
    unique_b = files_b - duplicate_files
    
    # 使用线程锁确保多线程环境下的文件操作安全
    lock = threading.Lock()
    moved_count = [0, 0]  # 用于统计移动的文件数量
    
    def move_files(files, source_folder, file_type, count_index):
        """
        移动文件到统一输出目录的内部函数
        
        参数：
        files: 要移动的文件集合
        source_folder: 源文件夹路径
        file_type: 文件类型标识（"filtered"或"raw"）
        count_index: 移动计数索引（0或1）
        """
        local_moved = 0
        for file in files:
            # 为文件添加前缀以避免不同目录中的同名文件冲突
            new_filename = f"{prefix}_{file_type}_{file}"
            src = os.path.join(source_folder, file)
            dst = os.path.join(unified_output_dir, new_filename)
            
            try:
                with lock:
                    shutil.move(src, dst)
                local_moved += 1
            except Exception as e:
                print(f"移动文件出错 {src}: {e}")
        
        moved_count[count_index] = local_moved
        return local_moved
    
    # 使用多线程同时移动两个文件夹中的独有文件
    with futures.ThreadPoolExecutor(max_workers=2) as executor:
        # 提交移动任务
        future_a = executor.submit(move_files, unique_a, folder_a, "filtered", 0)
        future_b = executor.submit(move_files, unique_b, folder_b, "raw", 1)
        
        # 等待任务完成
        future_a.result()
        future_b.result()
    
    return len(duplicate_files), moved_count[0] + moved_count[1]


def process_duplicate_images(parent_dir):
    """
    主处理函数：处理所有目录中的重复图像
    
    功能说明：
    1. 创建统一的输出目录
    2. 查找所有包含raw和filtered的目录
    3. 使用多线程并行处理各个目录
    4. 统计并显示处理结果
    5. 提供详细的进度反馈
    
    参数：
    parent_dir: 要处理的父目录路径
    """
    # 创建统一的输出目录
    base_output_dir = "/mnt/tmpdatasets"
    subdir_name = os.path.basename(parent_dir)
    unified_output_dir = os.path.join(base_output_dir, subdir_name)
    os.makedirs(unified_output_dir, exist_ok=True)
    
    # 查找所有包含 raw 和 filtered 的目录
    target_dirs = find_all_raw_filtered_dirs(parent_dir)
    
    if not target_dirs:
        print("未找到任何包含 raw 和 filtered 文件夹的目录")
        return
    
    print(f"找到 {len(target_dirs)} 个包含 raw 和 filtered 的目录")
    
    total_duplicates = 0
    total_unique_moved = 0
    
    # 使用多线程并行处理各个目录
    with futures.ThreadPoolExecutor() as executor:
        # 为每个目录创建处理任务
        future_to_dir = {
            executor.submit(process_directory, dir_info, unified_output_dir): dir_info 
            for dir_info in target_dirs
        }
        
        # 处理完成的任务
        for future in futures.as_completed(future_to_dir):
            dir_info = future_to_dir[future]
            try:
                duplicates, moved = future.result()
                total_duplicates += duplicates
                total_unique_moved += moved
                print(f"目录 {dir_info['root']} 处理完成。保留了 {duplicates} 个重复文件，移除了 {moved} 个不重复文件。")
            except Exception as exc:
                print(f"处理目录 {dir_info['root']} 时生成异常: {exc}")
    
    print(f"所有目录处理完成。总共保留了 {total_duplicates} 个重复文件，移除了 {total_unique_moved} 个不重复文件。")
    print(f"所有移除的文件已保存到: {unified_output_dir}")


# 使用示例
if __name__ == "__main__":
    parent_dir = r"/mnt/datasets/cvat_dataset/DYW_high_altitude_throwing/2025_09_12"
    process_duplicate_images(parent_dir)
