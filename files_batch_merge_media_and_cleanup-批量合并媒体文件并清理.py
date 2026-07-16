# batch_merge_media_files_and_cleanup-批量合并媒体文件并清理.py
"""
功能说明：
该脚本用于批量处理指定目录下的所有子文件夹，将子文件夹中的媒体文件（视频和图片）
直接移动到顶级目录中，并清理合并后产生的空文件夹。

处理流程：
1. 遍历指定目录下的所有子文件夹
2. 将每个子文件夹中的媒体文件直接移动到顶级目录
3. 移动完成后，删除所有空的子文件夹
4. 处理过程中显示文件移动和文件夹删除的操作日志

执行前目录结构示例：
有人片段/
├── 网络存储_4-BAX2030ZRM-C1门2_20250808080000_20250808180000_1
│   ├── 片段1_00-42-55-00-43-59.mp4
│   ├── 片段2_00-44-50-00-45-43.mp4
│   └── 片段3_00-49-02-00-49-27.mp4
├── 网络存储_4-BAX2030ZRM-C1门2_20250808080000_20250808180000_2
│   ├── 片段1_00-02-58-00-03-42.mp4
│   ├── 片段2_00-07-15-00-09-50.mp4
│   └── 片段3_00-12-43-00-13-41.mp4
└── 网络存储_4-BAX2030ZRM-C1门2_20250808080000_20250808180000_3
    ├── 片段1_00-07-37-00-08-00.mp4
    └── 片段2_00-10-43-00-11-32.mp4

执行后目录结构示例：
有人片段/
├── 片段1_00-42-55-00-43-59.mp4
├── 片段2_00-44-50-00-45-43.mp4
├── 片段3_00-49-02-00-49-27.mp4
├── 片段1_00-02-58-00-03-42.mp4
├── 片段2_00-07-15-00-09-50.mp4
├── 片段3_00-12-43-00-13-41.mp4
├── 片段1_00-07-37-00-08-00.mp4
└── 片段2_00-10-43-00-11-32.mp4
"""

import os
import shutil

def batch_merge_media_files_and_cleanup(top_level_folder):
    """
    批量合并媒体文件并清理空文件夹
    
    参数:
        top_level_folder (str): 要处理的顶级目录路径（如"有人片段"）
    """
    # 检查顶级文件夹是否存在
    if not os.path.exists(top_level_folder):
        print(f"顶级文件夹 {top_level_folder} 不存在!")
        return

    # 支持的媒体文件扩展名
    media_extensions = ('.mp4', '.avi', '.mkv', '.mov', '.flv', '.wmv', '.png', 
                       '.jpg', '.jpeg', '.gif', '.bmp', '.webp', '.m4v', '.3gp')
    
    total_moved = 0
    total_deleted = 0

    print(f"开始处理顶级文件夹: {top_level_folder}")
    
    # 第一步：收集所有需要移动的媒体文件
    files_to_move = []
    for item in os.listdir(top_level_folder):
        item_path = os.path.join(top_level_folder, item)
        
        # 只处理子文件夹，跳过文件
        if os.path.isdir(item_path):
            for root, dirs, files in os.walk(item_path):
                for file in files:
                    if file.lower().endswith(media_extensions):
                        source_path = os.path.join(root, file)
                        files_to_move.append((source_path, file, item))
    
    # 移动所有媒体文件到顶级文件夹
    for source_path, file, original_folder in files_to_move:
        target_path = os.path.join(top_level_folder, file)
        
        # 处理文件名冲突
        counter = 1
        original_target = target_path
        while os.path.exists(target_path):
            name, ext = os.path.splitext(file)
            target_path = os.path.join(top_level_folder, f"{name}_{counter}{ext}")
            counter += 1
        
        # 移动媒体文件到顶级文件夹
        try:
            shutil.move(source_path, target_path)
            print(f"已移动: {file} 从 {original_folder} 到 {os.path.basename(top_level_folder)}")
            if target_path != original_target:
                print(f"  重命名: {os.path.basename(original_target)} -> {os.path.basename(target_path)}")
            total_moved += 1
        except Exception as e:
            print(f"移动 {file} 时出错: {e}")
    
    # 第二步：删除所有空的子文件夹
    deleted_folders = set()
    for item in os.listdir(top_level_folder):
        item_path = os.path.join(top_level_folder, item)
        
        # 只处理子文件夹
        if os.path.isdir(item_path):
            # 检查文件夹是否为空
            try:
                if not os.listdir(item_path):
                    # 删除空文件夹
                    shutil.rmtree(item_path)
                    print(f"已删除空文件夹: {item}")
                    total_deleted += 1
                    deleted_folders.add(item_path)
                else:
                    # 如果文件夹不为空，尝试删除其中的空子文件夹
                    for root, dirs, files in os.walk(item_path, topdown=False):
                        # 跳过已删除的文件夹
                        if root in deleted_folders:
                            continue
                            
                        # 如果当前目录为空，则删除
                        if not os.listdir(root):
                            try:
                                os.rmdir(root)
                                relative_path = os.path.relpath(root, top_level_folder)
                                print(f"已删除空子文件夹: {relative_path}")
                                total_deleted += 1
                                deleted_folders.add(root)
                            except OSError:
                                # 忽略删除失败的情况（可能文件夹不为空）
                                pass
            except Exception as e:
                print(f"处理文件夹 {item} 时出错: {e}")
    
    print(f"\n处理完成: 共移动了 {total_moved} 个文件, 删除了 {total_deleted} 个空文件夹")

if __name__ == "__main__":
    # 设置要处理的顶级目录路径
    top_level_folder = "/mnt/tmpdatasets/有人片段-4-BAX2430ZRX-C1门2"
    
    # 执行批量合并和清理操作
    batch_merge_media_files_and_cleanup(top_level_folder)