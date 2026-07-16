# image_duplicate_mover-图像重复文件移动器.py
"""
功能说明：
该脚本用于批量处理图像文件，通过计算图像的感知哈希值来识别重复图像，
并将重复图像移动到指定目录。支持多种图像格式，使用进度条显示处理进度，
并实时统计重复图像数量。

主要处理流程：
1. 遍历指定目录下的所有图像文件（支持PNG/JPG/JPEG/BMP/GIF格式）
2. 对每张图像计算哈希值（使用差异哈希dHash算法）
3. 比较哈希值判断是否为重复图像：
   - 若哈希值已存在，则移动该图像到重复文件目录
   - 若哈希值不存在，则将该哈希值加入集合
4. 实时显示处理进度和移动的重复图像数量
5. 最终统计并输出处理结果

哈希算法说明：
- 差异哈希(dHash)：通过比较相邻像素差异计算哈希值，适合识别内容相似但尺寸/亮度不同的图像
- 可选其他算法（注释中提供）：
  * 感知哈希(pHash)：基于图像频率特征，适合识别不同动作人像
  * 均值哈希(aHash)：基于像素平均值，适合识别完全相同或仅有轻微颜色变化的图像

参数说明：
- folder_path: 待处理的图像文件夹路径
- move_to_dir: 重复图像移动的目标目录
- hash_size: 哈希计算尺寸（默认8，值越大识别越严格）
"""

import os
import imagehash
from PIL import Image
from tqdm import tqdm
import sys
import shutil

# 设置图片文件夹路径
folder_path =r"/mnt/tmpdatasets/helmet"
# 设置移动重复图片的目标目录
move_to_dir = r"/mnt/tmpdatasets/helmet1"

# 创建目标目录（如果不存在）
os.makedirs(move_to_dir, exist_ok=True)

# 用来存储图片的哈希值
hashes = set()
moved_count = 0  # 重复图像移动计数器

# 定义支持的图片格式
supported_formats = {'.png', '.jpg', '.jpeg', '.bmp', '.gif'}

# 获取所有支持的图片文件
image_files = [
    os.path.join(folder_path, filename) for filename in os.listdir(folder_path)
    if os.path.isfile(os.path.join(folder_path, filename)) and
       os.path.splitext(filename.lower())[1] in supported_formats
]

# 使用 tqdm 创建进度条
with tqdm(total=len(image_files), desc="处理图像", position=0, leave=True) as pbar:
    for file_path in image_files:
        try:
            with Image.open(file_path) as img:
                # 使用差异哈希(dHash)算法计算图像哈希值
                # hash_size越大，识别越严格（保留的图像越多）
                #img_hash = imagehash.dhash(img, hash_size=16)
                
                # 可选其他哈希算法（取消注释使用）：
                # 感知哈希(pHash)：适合识别不同动作人像
                img_hash = imagehash.phash(img, hash_size=8)
                # 均值哈希(aHash)：适合识别完全相同或轻微颜色变化的图像
                # img_hash = imagehash.average_hash(img)
                
            if img_hash in hashes:
                # 移动重复图像到目标目录
                dest_path = os.path.join(move_to_dir, os.path.basename(file_path))
                shutil.move(file_path, dest_path)
                moved_count += 1

                # 实时更新移动数量显示
                sys.stdout.write(f"\r已移动重复图像: {moved_count}")
                sys.stdout.flush()
            else:
                # 添加新哈希值到集合
                hashes.add(img_hash)
        except Exception as e:
            # 输出错误信息但不中断处理
            tqdm.write(f"处理 {file_path} 时出错: {e}")
        finally:
            # 更新进度条
            pbar.update(1)

    # 确保移动数量显示完整
    sys.stdout.write("\n")
    sys.stdout.flush()

# 输出最终统计结果
print(f"总重复图像移动数量: {moved_count}")
print(f"保留的唯一图像数量: {len(hashes)}")
print(f"重复图像已移动至: {move_to_dir}")
