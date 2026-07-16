# Move_Specific_Images_Advanced-移动特定图片增强版.py
import os
import shutil

def move_specific_images_advanced(source_dir, target_dir):
    """
    移动指定路径中以_1.png结尾的图片到新路径（增强版）
    
    功能说明：
    1. 检查源目录是否存在，不存在则报错退出
    2. 自动创建目标目录（如果不存在）
    3. 遍历源目录中的所有文件
    4. 筛选出以_1.png结尾的图片文件
    5. 将匹配的文件移动到目标目录
    6. 记录并显示操作结果统计信息
    
    参数：
    source_dir: 源目录路径（需要处理的图片所在目录）
    target_dir: 目标目录路径（移动后图片存放目录）
    
    注意事项：
    - 仅处理文件（跳过目录）
    - 保留原始文件名不变
    - 显示详细的操作进度和结果统计
    - 处理过程中捕获并显示异常信息
    """
    # 检查源目录是否存在
    if not os.path.exists(source_dir):
        print(f"错误：源目录 '{source_dir}' 不存在！")
        return
    
    # 确保目标目录存在
    if not os.path.exists(target_dir):
        try:
            os.makedirs(target_dir)
            print(f"创建目标目录: {target_dir}")
        except OSError as e:
            print(f"创建目标目录失败: {e}")
            return
    
    # 初始化计数器
    moved_count = 0  # 成功移动的文件数
    error_count = 0  # 出错的文件数
    
    print("开始搜索并移动文件...")
    
    # 遍历源目录中的所有文件
    for filename in os.listdir(source_dir):
        # 检查文件是否以_1.png结尾
        if filename.endswith('_1.png'):
            source_path = os.path.join(source_dir, filename)
            target_path = os.path.join(target_dir, filename)
            
            try:
                # 检查是否为文件（避免移动目录）
                if os.path.isfile(source_path):
                    # 移动文件
                    shutil.move(source_path, target_path)
                    print(f"✓ 已移动: {filename}")
                    moved_count += 1
                else:
                    print(f"⚠ 跳过目录: {filename}")
            except Exception as e:
                print(f"✗ 移动文件 {filename} 时出错: {e}")
                error_count += 1
    
    # 输出操作结果统计
    print("\n" + "="*50)
    print("移动操作完成！")
    print(f"成功移动: {moved_count} 个文件")
    print(f"出错: {error_count} 个文件")
    print("="*50)

# 主程序入口
if __name__ == "__main__":
    # 设置源目录和目标目录路径
    source_directory = "/mnt/datasets/cvat_dataset/DYW_high_altitude_throwing/2025_08_21_output_images_10ms/filtered"
    target_directory = "/mnt/caohui/picture"
    
    # 调用函数执行移动操作
    move_specific_images_advanced(source_directory, target_directory)
