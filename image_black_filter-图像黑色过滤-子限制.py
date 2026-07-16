# image_black_filter-图像黑色过滤.py
"""
功能说明：
该脚本用于批量处理图像，将满足以下任一条件的图像移动至分离目录：
1. 形态学处理后仅含单个小面积（<200像素）噪点区域；
2. 在固定矩形区域（略微扩大后的ROI）内存在非黑色像素，且该噪点（连通区域）完全位于该区域内。

其余图像保留在原位置。
处理流程：
1. 遍历指定目录下所有子文件夹，收集全部图像路径
2. 对每张图像：
   a. 提取非黑色部分（噪点）
   b. 形态学操作（闭运算+开运算）清理噪点区域
   c. 查找连通区域，获取数量及最大面积
   d. 检查指定ROI区域内是否存在完全包含的连通区域
3. 分类规则：
   - 若 (连通区域==1 且 最大面积<200) 或 ROI内存在完全包含的连通区域 → 移至“分离目录”
   - 否则保留原位置
4. 多线程并行处理，显示进度条和详细统计
"""

import cv2
import os
import shutil
import numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from tqdm import tqdm

# 定义感兴趣区域 (ROI) 的左上角和右下角坐标 (x1, y1, x2, y2)
# 原区域 (401,86)-(422,103)，每边扩展5像素 -> (396,81)-(427,108)
ROI_RECT = (396, 81, 427, 108)  # 注意：x为列，y为行

def process_image(args):
    """
    处理单个图像，返回路径、最大面积、连通区域数量和ROI内是否有完全包含的连通区域
    
    参数:
    args: (img_path, black_threshold, roi_rect)
    
    返回:
    (img_path, max_area, num_components, has_roi_noise)
        has_roi_noise: 是否存在完全位于ROI内的连通区域（非背景）
    """
    img_path, black_threshold, roi_rect = args
    x1, y1, x2, y2 = roi_rect
    
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    img_file = os.path.basename(img_path)
    if not img_file.lower().endswith(img_exts):
        return img_path, None, None, False
    
    img = cv2.imread(img_path)
    if img is None:
        return img_path, None, None, False
    
    h, w = img.shape[:2]
    
    # 提取非黑色噪点（全图）
    black_mask = np.all(img <= black_threshold, axis=2)
    noise_mask = np.invert(black_mask).astype(np.uint8) * 255
    
    # 形态学操作：先闭后开
    kernel = np.ones((3, 3), np.uint8)
    closed = cv2.morphologyEx(noise_mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # 连通区域分析
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        cleaned, connectivity=8
    )
    num_components = num_labels - 1
    max_area = 0
    if num_components > 0:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = max(areas) if areas.size > 0 else 0
    
    # 检查ROI区域内是否存在完全包含的连通区域
    has_roi_noise = False
    # 确保ROI在图像边界内
    if x1 < w and y1 < h and x2 >= 0 and y2 >= 0:
        # 裁剪有效区域（防止越界）
        roi_x1 = max(0, x1)
        roi_y1 = max(0, y1)
        roi_x2 = min(w - 1, x2)
        roi_y2 = min(h - 1, y2)
        if roi_x1 <= roi_x2 and roi_y1 <= roi_y2:
            # 提取ROI内的掩码
            roi_cleaned = cleaned[roi_y1:roi_y2+1, roi_x1:roi_x2+1]
            if np.any(roi_cleaned > 0):
                # 存在非黑像素，进一步检查是否至少有一个连通区域完全位于ROI内
                # 遍历所有连通区域（跳过背景）
                for i in range(1, num_labels):
                    x = stats[i, cv2.CC_STAT_LEFT]
                    y = stats[i, cv2.CC_STAT_TOP]
                    w_comp = stats[i, cv2.CC_STAT_WIDTH]
                    h_comp = stats[i, cv2.CC_STAT_HEIGHT]
                    # 检查该连通区域是否与ROI有交集
                    if (x + w_comp > roi_x1 and x < roi_x2 + 1 and
                        y + h_comp > roi_y1 and y < roi_y2 + 1):
                        # 检查该连通区域是否完全位于ROI内部（包含边界）
                        if (x >= roi_x1 and y >= roi_y1 and
                            x + w_comp <= roi_x2 + 1 and
                            y + h_comp <= roi_y2 + 1):
                            has_roi_noise = True
                            break
    
    return img_path, max_area, num_components, has_roi_noise

def get_all_image_paths(root_dir):
    """
    递归获取所有图像文件路径
    """
    all_image_paths = []
    img_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
    for foldername, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.lower().endswith(img_exts):
                img_path = os.path.join(foldername, filename)
                all_image_paths.append(img_path)
    return all_image_paths

def process_all_images(root_dir, separate_root_dir, black_threshold, max_workers, roi_rect):
    """
    处理所有图片，分类：满足条件则移至分离目录，否则保留
    """
    print("正在收集所有图片路径...")
    all_image_paths = get_all_image_paths(root_dir)
    
    if not all_image_paths:
        print("没有找到需要处理的图片")
        return
    
    print(f"找到 {len(all_image_paths)} 张图片需要处理")
    
    args_list = [(path, black_threshold, roi_rect) for path in all_image_paths]
    
    separated_count = 0   # 分离
    kept_count = 0        # 保留
    error_count = 0       # 读取错误
    
    start_time = time.time()
    
    with tqdm(total=len(all_image_paths), desc="处理进度", ncols=80,
              mininterval=0.5, maxinterval=1.0, ascii=True,
              bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as pbar:
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_img = {executor.submit(process_image, args): args[0] for args in args_list}
            
            for future in as_completed(future_to_img):
                img_path, max_area, num_components, has_roi_noise = future.result()
                
                if img_path is None or max_area is None:
                    error_count += 1
                    pbar.update(1)
                    continue
                
                # 计算相对路径
                rel_path = os.path.relpath(os.path.dirname(img_path), root_dir)
                if rel_path == '.':
                    rel_path = ''
                
                img_file = os.path.basename(img_path)
                
                # 判断是否满足分离条件（OR）
                if (num_components == 1 and max_area < 200) or has_roi_noise:
                    dest_dir = os.path.join(separate_root_dir, rel_path)
                    Path(dest_dir).mkdir(parents=True, exist_ok=True)
                    dest_path = os.path.join(dest_dir, img_file)
                    shutil.move(img_path, dest_path)
                    separated_count += 1
                else:
                    kept_count += 1
                
                pbar.update(1)
                pbar.set_postfix({
                    "分离": separated_count,
                    "保留": kept_count,
                    "错误": error_count
                }, refresh=False)
    
    print()
    total_time = time.time() - start_time
    print(f"处理完成: 分离 {separated_count} 张, 保留 {kept_count} 张, 错误 {error_count} 张, "
          f"总耗时: {total_time:.2f}秒, 平均: {total_time/len(all_image_paths):.3f}秒/张")

if __name__ == "__main__":
    # 配置目录路径
    SOURCE_DIR = "/mnt/datasets/tmp2/苍南核电数据/Result-1-3"
    SEPARATE_ROOT_DIR = "/mnt/datasets/tmp2/苍南核电数据/size200"
    
    MAX_WORKERS = 16       # 线程数
    BLACK_THRESHOLD = 10   # 黑色阈值
    
    # 使用全局定义的ROI
    process_all_images(
        root_dir=SOURCE_DIR,
        separate_root_dir=SEPARATE_ROOT_DIR,
        black_threshold=BLACK_THRESHOLD,
        max_workers=MAX_WORKERS,
        roi_rect=ROI_RECT
    )