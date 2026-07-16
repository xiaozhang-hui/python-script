# image_black_filter-图像黑色过滤.py
"""
功能说明：
该脚本用于批量处理图像，识别并移动几乎全黑的图像文件。
通过分析图像中的噪点区域面积，将噪点面积小于阈值的图像（即几乎全黑的图像）
移动到指定的删除目录中，保留有效图像。支持多线程处理提高效率。

主要处理流程：
1. 遍历指定目录下的目标子文件夹，收集所有图像文件路径
2. 对每张图像进行以下处理：
   a. 读取图像文件
   b. 提取非黑色部分（噪点）
   c. 使用形态学操作（闭运算+开运算）处理噪点区域
   d. 计算最大连通噪点区域的面积
3. 根据噪点面积阈值判断：
   - 噪点面积 < 50：移动到删除目录
   - 噪点面积 ≥ 50：保留在原位置
4. 使用多线程并行处理，显示进度条和统计信息
"""

import cv2
import os
import shutil
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from tqdm import tqdm

def process_image(args):
    """
    处理单个图像的函数，用于多线程处理
    
    参数:
    args: 包含所有参数的元组 (img_path, delete_dir, black_threshold)
        img_path: 图像文件路径
        delete_dir: 删除目录路径
        black_threshold: 黑色阈值（0-255）
    
    返回:
    元组 (img_path, max_area)
        img_path: 图像文件路径
        max_area: 最大噪点区域面积（像素数）
    """
    img_path, delete_dir, black_threshold = args
    
    # 支持的图片格式
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    img_file = os.path.basename(img_path)
    
    # 跳过非图像文件
    if not img_file.lower().endswith(img_exts):
        return None, None
    
    # 读取图像，读取失败则跳过
    img = cv2.imread(img_path)
    if img is None:
        return None, None

    # 1. 颜色过滤：提取非黑色部分（噪点）
    # 创建黑色掩码：所有通道值都小于等于阈值的像素视为黑色
    black_mask = np.all(img <= black_threshold, axis=2)
    # 噪点掩码：非黑色区域（取反黑色掩码）
    noise_mask = np.invert(black_mask).astype(np.uint8) * 255

    # 2. 形态学操作：先闭后开
    # 闭运算：填充小孔洞，连接邻近区域
    # 开运算：去除小噪点，平滑边界
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(noise_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=2)

    # 3. 查找连通区域
    # 使用8连通性分析，获取连通区域统计信息
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        cleaned, connectivity=8
    )

    # 4. 计算最大噪点区域面积（跳过背景标签0）
    max_area = 0
    if num_labels > 1:
        # 跳过背景（标签0），只处理前景区域
        areas = stats[1:, cv2.CC_STAT_AREA]  # 跳过背景
        max_area = max(areas) if areas.size > 0 else 0

    return img_path, max_area

def get_all_image_paths(root_dir, target_subdirs):
    """
    获取所有需要处理的图片路径
    
    参数:
    root_dir: 根目录路径
    target_subdirs: 目标子目录名称列表
    
    返回:
    元组 (all_image_paths, delete_dirs)
        all_image_paths: 所有图像文件路径列表
        delete_dirs: 字典 {图像路径: 对应的删除目录路径}
    """
    all_image_paths = []
    delete_dirs = {}
    
    # 遍历根目录下的所有文件夹
    for foldername, subfolders, filenames in os.walk(root_dir):
        # 检查当前文件夹是否是目标子目录
        if os.path.basename(foldername) in target_subdirs:
            # 计算相对于根目录的相对路径
            rel_path = os.path.relpath(foldername, start=root_dir)
            
            # 支持的图片格式
            img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
            
            # 获取所有图片路径
            for img_file in os.listdir(foldername):
                if img_file.lower().endswith(img_exts):
                    img_path = os.path.join(foldername, img_file)
                    all_image_paths.append(img_path)
                    
                    # 记录每个图片对应的删除目录
                    delete_dirs[img_path] = os.path.join(DELETE_ROOT_DIR, rel_path)
    
    return all_image_paths, delete_dirs

def process_all_images(root_dir, delete_root_dir, target_subdirs, black_threshold, max_workers):
    """
    处理所有目标子文件夹中的图片
    
    参数:
    root_dir: 根目录路径
    delete_root_dir: 纯黑图片根目录路径
    target_subdirs: 要处理的子目录名称列表
    black_threshold: 黑色阈值（0-255）
    max_workers: 最大线程数
    """
    print("正在收集所有图片路径...")
    all_image_paths, delete_dirs = get_all_image_paths(root_dir, target_subdirs)
    
    if not all_image_paths:
        print("没有找到需要处理的图片")
        return
    
    print(f"找到 {len(all_image_paths)} 张图片需要处理")
    
    # 创建所有需要的删除目录
    for delete_dir in set(delete_dirs.values()):
        Path(delete_dir).mkdir(parents=True, exist_ok=True)
    
    # 准备多线程参数
    args_list = [(path, delete_dirs[path], black_threshold) for path in all_image_paths]
    
    # 初始化统计计数器
    moved_count = 0    # 移动的图片数量
    kept_count = 0     # 保留的图片数量
    error_count = 0    # 处理错误的图片数量
    
    start_time = time.time()
    
    # 优化进度条显示
    with tqdm(
        total=len(all_image_paths),
        desc="处理进度",
        ncols=80,          # 限制进度条宽度为80字符
        mininterval=0.5,    # 最小刷新间隔0.5秒
        maxinterval=1.0,    # 最大刷新间隔1.0秒
        ascii=True,         # 使用ASCII字符确保兼容性
        bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'
    ) as pbar:
        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            future_to_img = {executor.submit(process_image, args): args[0] for args in args_list}
            
            # 处理完成的任务
            for future in as_completed(future_to_img):
                img_path, max_area = future.result()
                if img_path is None:
                    error_count += 1
                    pbar.update(1)
                    continue
                
                # 获取对应的删除目录
                delete_dir = delete_dirs[img_path]
                img_file = os.path.basename(img_path)
                
                # 分类移动图片
                if max_area < 50:
                    # 移动到删除目录
                    dest_path = os.path.join(delete_dir, img_file)
                    shutil.move(img_path, dest_path)
                    moved_count += 1
                else:
                    # 保留在原位置
                    kept_count += 1
                
                pbar.update(1)
                # 更新进度条后缀统计信息
                pbar.set_postfix({
                    "移动": moved_count, 
                    "保留": kept_count, 
                    "错误": error_count
                }, refresh=False)  # 禁用自动刷新，由进度条统一控制
    
    # 进度条完成后打印换行符，确保后续输出不重叠
    print()
    
    # 计算总耗时和平均处理时间
    total_time = time.time() - start_time
    print(f"处理完成: "
          f"移动 {moved_count} 张, 保留 {kept_count} 张, 错误 {error_count} 张, "
          f"总耗时: {total_time:.2f}秒, 平均: {total_time/len(all_image_paths):.3f}秒/张")

if __name__ == "__main__":
    # 配置目录路径
    SOURCE_DIR = "/mnt/datasets/cvat_dataset/DYW_high_altitude_throwing/2025-09-12-1/2025-09-12"
    DELETE_ROOT_DIR = "/mnt/tmpdatasets/de"
    
    # 指定要处理的子文件夹名称
    TARGET_SUBDIRS = ["filtered"]
    
    # 设置最大线程数 (根据你的CPU核心数调整)
    MAX_WORKERS = 16
    
    # 执行处理
    process_all_images(
        root_dir=SOURCE_DIR,
        delete_root_dir=DELETE_ROOT_DIR,
        target_subdirs=TARGET_SUBDIRS,
        black_threshold=10,
        max_workers=MAX_WORKERS
    )
