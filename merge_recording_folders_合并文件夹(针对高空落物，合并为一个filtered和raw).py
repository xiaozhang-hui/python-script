# merge_recording_folders_合并录制文件夹.py
import os
import shutil

def merge_folders(source_dirs, target_base):
    """
    合并多个源目录中的filtered和raw文件夹到目标目录
    
    功能说明：
    1. 遍历所有源目录，查找其中的filtered和raw子文件夹
    2. 将这些子文件夹中的内容复制到目标基础目录下的对应文件夹中
    3. 自动处理文件名冲突，通过添加数字后缀重命名重复文件
    4. 统计并返回合并的文件数量
    
    参数：
        source_dirs: 包含所有源目录路径的列表
        target_base: 目标基础目录路径，合并后的文件将存放在此目录下的filtered和raw子目录中
    """
    # 创建目标目录结构
    filtered_target = os.path.join(target_base, "filtered")  # 合并后的filtered文件夹路径
    raw_target = os.path.join(target_base, "raw")            # 合并后的raw文件夹路径
    os.makedirs(filtered_target, exist_ok=True)              # 创建filtered目标目录（如果不存在）
    os.makedirs(raw_target, exist_ok=True)                   # 创建raw目标目录（如果不存在）
    
    print(f"开始合并 {len(source_dirs)} 个目录...")
    
    # 初始化计数器
    filtered_count = 0  # 记录合并的filtered文件数量
    raw_count = 0        # 记录合并的raw文件数量
    
    # 遍历所有源目录进行合并
    for i, source_dir in enumerate(source_dirs, 1):
        print(f"处理目录 {i}/{len(source_dirs)}: {os.path.basename(source_dir)}")
        
        # 构建源目录中的filtered和raw文件夹路径
        filtered_source = os.path.join(source_dir, "filtered")
        raw_source = os.path.join(source_dir, "raw")
        
        # 合并filtered文件夹内容
        if os.path.exists(filtered_source):
            print(f"  合并filtered文件夹...")
            for item in os.listdir(filtered_source):
                source_item = os.path.join(filtered_source, item)  # 源文件/文件夹完整路径
                target_item = os.path.join(filtered_target, item)  # 目标文件/文件夹完整路径
                
                # 处理文件名冲突：如果目标文件已存在，添加数字后缀
                if os.path.exists(target_item):
                    base, ext = os.path.splitext(item)  # 分离文件名和扩展名
                    counter = 1
                    while os.path.exists(target_item):
                        new_name = f"{base}_{counter}{ext}"  # 生成新文件名
                        target_item = os.path.join(filtered_target, new_name)
                        counter += 1
                
                # 根据类型复制文件或文件夹
                if os.path.isdir(source_item):
                    shutil.copytree(source_item, target_item)  # 递归复制整个文件夹
                    filtered_count += 1
                else:
                    shutil.copy2(source_item, target_item)     # 复制文件并保留元数据
                    filtered_count += 1
        
        # 合并raw文件夹内容
        if os.path.exists(raw_source):
            print(f"  合并raw文件夹...")
            for item in os.listdir(raw_source):
                source_item = os.path.join(raw_source, item)    # 源文件/文件夹完整路径
                target_item = os.path.join(raw_target, item)    # 目标文件/文件夹完整路径
                
                # 处理文件名冲突：如果目标文件已存在，添加数字后缀
                if os.path.exists(target_item):
                    base, ext = os.path.splitext(item)  # 分离文件名和扩展名
                    counter = 1
                    while os.path.exists(target_item):
                        new_name = f"{base}_{counter}{ext}"  # 生成新文件名
                        target_item = os.path.join(raw_target, new_name)
                        counter += 1
                
                # 根据类型复制文件或文件夹
                if os.path.isdir(source_item):
                    shutil.copytree(source_item, target_item)  # 递归复制整个文件夹
                    raw_count += 1
                else:
                    shutil.copy2(source_item, target_item)     # 复制文件并保留元数据
                    raw_count += 1
    
    # 输出合并结果统计
    print(f"合并完成! 共合并了 {filtered_count} 个filtered文件和 {raw_count} 个raw文件")

def find_recording_directories(base_path):
    """
    在指定基础目录下查找所有以"recording_"开头的目录
    
    功能说明：
    1. 递归遍历基础目录及其所有子目录
    2. 查找所有以"recording_"开头的目录
    3. 返回找到的所有recording目录路径列表
    
    参数：
        base_path: 要搜索的基础目录路径
        
    返回：
        list: 包含所有找到的recording目录路径的列表
    """
    recording_dirs = []  # 存储找到的recording目录路径
    
    # 递归遍历目录结构
    for root, dirs, files in os.walk(base_path):
        for dir_name in dirs:
            # 检查目录名是否以"recording_"开头
            if dir_name.startswith("recording_"):
                recording_path = os.path.join(root, dir_name)  # 构建完整路径
                recording_dirs.append(recording_path)
                print(f"找到recording目录: {recording_path}")
    
    return recording_dirs

def process_specific_directory(base_path):
    """
    处理指定的基础目录，合并其中所有recording目录的filtered和raw文件夹
    
    功能说明：
    1. 检查基础目录是否存在
    2. 查找基础目录下所有recording目录
    3. 验证每个recording目录是否包含filtered或raw文件夹
    4. 调用merge_folders函数合并所有有效目录
    5. 输出合并结果统计
    
    参数：
        base_path: 要处理的基础目录路径
        
    返回：
        bool: 处理成功返回True，失败返回False
    """
    # 检查基础目录是否存在
    if not os.path.exists(base_path):
        print(f"错误: 目录 '{base_path}' 不存在")
        return False
    
    print(f"开始处理目录: {base_path}")
    print("=" * 50)
    
    # 查找所有recording目录
    recording_dirs = find_recording_directories(base_path)
    
    if not recording_dirs:
        print("未找到任何recording目录")
        return False
    
    print(f"\n共找到 {len(recording_dirs)} 个recording目录")
    
    # 检查每个recording目录是否包含filtered和raw文件夹
    valid_recording_dirs = []  # 存储有效的recording目录
    for recording_dir in recording_dirs:
        filtered_path = os.path.join(recording_dir, "filtered")
        raw_path = os.path.join(recording_dir, "raw")
        
        has_filtered = os.path.exists(filtered_path)  # 检查filtered文件夹是否存在
        has_raw = os.path.exists(raw_path)            # 检查raw文件夹是否存在
        
        print(f"目录: {os.path.basename(recording_dir)}")
        print(f"  filtered: {'存在' if has_filtered else '缺失'}")
        print(f"  raw: {'存在' if has_raw else '缺失'}")
        
        # 只要包含filtered或raw文件夹之一就认为是有效目录
        if has_filtered or has_raw:
            valid_recording_dirs.append(recording_dir)
    
    if not valid_recording_dirs:
        print("没有找到包含filtered或raw文件夹的有效recording目录")
        return False
    
    print(f"\n开始合并 {len(valid_recording_dirs)} 个有效recording目录...")
    
    # 合并目录
    merge_folders(valid_recording_dirs, base_path)
    
    # 显示最终合并结果
    filtered_target = os.path.join(base_path, "filtered")
    raw_target = os.path.join(base_path, "raw")
    
    if os.path.exists(filtered_target):
        filtered_items = len(os.listdir(filtered_target))
        print(f"合并后的filtered目录包含 {filtered_items} 个项目")
    
    if os.path.exists(raw_target):
        raw_items = len(os.listdir(raw_target))
        print(f"合并后的raw目录包含 {raw_items} 个项目")
    
    return True

def main():
    """
    主函数：程序入口点
    
    功能说明：
    1. 设置要处理的目标目录路径
    2. 调用process_specific_directory函数处理目录
    3. 输出处理结果信息
    """
    # 指定要处理的目录路径
    target_directory = "/mnt/datasets/cvat_dataset/DYW_high_altitude_throwing/2025_09_12/33ms"
    
    print("开始处理目录合并任务")
    print("目标目录:", target_directory)
    print("=" * 60)
    
    # 处理指定目录
    success = process_specific_directory(target_directory)
    
    # 输出最终结果
    if success:
        print("\n" + "=" * 60)
        print("任务完成! 所有文件已成功合并")
        print(f"合并结果保存在:")
        print(f"  - {os.path.join(target_directory, 'filtered')}")
        print(f"  - {os.path.join(target_directory, 'raw')}")
    else:
        print("\n任务失败! 请检查目录结构和文件")

if __name__ == "__main__":
    main()
