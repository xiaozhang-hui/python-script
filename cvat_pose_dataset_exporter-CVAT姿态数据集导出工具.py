#!/usr/bin/env python3
"""
CVAT多任务数据集组织器 - 配置简化版
直接修改下方配置参数即可使用
"""

import os
import sys
import zipfile
import tempfile
import shutil
import xml.etree.ElementTree as ET
from datetime import datetime
from cvat_sdk import make_client


# =============================================================================
# 配置区域 - 直接修改这里的参数
# =============================================================================

# CVAT服务器配置
CVAT_HOST = "http://192.168.100.101:8080"
CVAT_USERNAME = "mengmeiye"
CVAT_PASSWORD = "stmf@888"

# 要处理的任务ID列表 - 修改这里添加您的任务ID
TASK_IDS = [3299, 3300, 3301,3302,3303,3304,3305,3306,3307,3308,3309,3310,3311,3312,3313,3314,3315,3316,3317,3318,3319,3320,3321,3322,3323,3324,3325,3326,3327,3328,3329,3330]

# 图片根目录 - 从XML中的相对路径拼接的根目录
IMAGE_ROOT = "/mnt/datasets/cvat_dataset"

# 输出根目录 - 符合您要求的路径
OUTPUT_ROOT = "/mnt/caohui/Keypoints"

# =============================================================================
# 主要处理函数
# =============================================================================

def download_and_extract_cvat_annotations(task_id, temp_dir):
    """下载并解压CVAT标注"""
    print(f"  下载任务 {task_id} 的标注数据...")
    
    task_temp_dir = os.path.join(temp_dir, f"task_{task_id}")
    os.makedirs(task_temp_dir, exist_ok=True)
    
    try:
        with make_client(host=CVAT_HOST, credentials=(CVAT_USERNAME, CVAT_PASSWORD)) as client:
            task = client.tasks.retrieve(task_id)
            
            zip_filename = f"task_{task_id}_annotations.zip"
            zip_path = os.path.join(task_temp_dir, zip_filename)
            
            task.export_dataset(
                format_name='CVAT for images 1.1',
                filename=zip_path,
                include_images=False
            )
            
            # 解压文件
            extract_dir = os.path.join(task_temp_dir, "extracted")
            os.makedirs(extract_dir, exist_ok=True)
            
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            
            print(f"  任务 {task_id} 下载完成")
            return extract_dir
            
    except Exception as e:
        print(f"  任务 {task_id} 下载失败: {e}")
        return None


def find_annotations_xml(directory):
    """查找XML文件"""
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.xml'):
                return os.path.join(root, file)
    return None


def extract_folder_name(image_path):
    """从图片路径提取文件夹名"""
    parts = image_path.split('/')
    if len(parts) >= 2:
        return parts[1]  # 返回第二级目录名
    return "default_folder"


def parse_images_from_xml(xml_path, task_id):
    """解析XML获取图片信息"""
    print(f"  解析任务 {task_id} 的XML文件...")
    
    image_infos = []
    folder_names = set()
    
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        
        for image_elem in root.findall('image'):
            name_attr = image_elem.get('name', '')
            if name_attr:
                folder_name = extract_folder_name(name_attr)
                folder_names.add(folder_name)
                
                absolute_path = os.path.join(IMAGE_ROOT, name_attr)
                
                image_infos.append({
                    'name': name_attr,
                    'absolute_path': absolute_path,
                    'folder_name': folder_name,
                    'exists': os.path.exists(absolute_path)
                })
        
        # 使用第一个文件夹名作为该任务的主文件夹
        main_folder = list(folder_names)[0] if folder_names else f"task_{task_id}"
        
        print(f"  任务 {task_id}: {len(image_infos)} 个图片，文件夹: {main_folder}")
        return main_folder, image_infos
        
    except Exception as e:
        print(f"  任务 {task_id} XML解析失败: {e}")
        return None, []


def create_directories(output_root, folder_name, task_id):
    """创建目录结构"""
    task_dir = os.path.join(output_root, folder_name)
    images_dir = os.path.join(task_dir, "images")
    labels_dir = os.path.join(task_dir, "labels")
    
    # 创建目录
    for directory in [task_dir, images_dir, labels_dir]:
        os.makedirs(directory, exist_ok=True)
    
    return images_dir, labels_dir


def copy_images(image_infos, images_dir):
    """复制图片文件"""
    copied = 0
    not_found = 0
    
    print(f"  复制图片到: {images_dir}")
    
    for img_info in image_infos:
        source_path = img_info['absolute_path']
        name = img_info['name']
        
        # 提取子路径（去掉Keypoints和ND_smoke前缀）
        sub_path = '/'.join(name.split('/')[2:])
        dest_path = os.path.join(images_dir, sub_path)
        
        # 创建目录
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        
        if not img_info['exists']:
            not_found += 1
            continue
        
        try:
            shutil.copy2(source_path, dest_path)
            copied += 1
        except Exception as e:
            print(f"    复制失败 {name}: {e}")
    
    print(f"  复制完成: 成功{copied}个, 未找到{not_found}个")
    return copied, not_found


def copy_annotations(xml_path, labels_dir, task_id):
    """复制标注文件"""
    dest_path = os.path.join(labels_dir, "annotations.xml")
    
    try:
        shutil.copy2(xml_path, dest_path)
        print(f"  标注文件保存: labels/annotations.xml")
        return True
    except Exception as e:
        print(f"  标注文件复制失败: {e}")
        return False


def process_task(task_id, output_root, temp_dir):
    """处理单个任务"""
    print(f"\n[处理任务 {task_id}]")
    
    # 1. 下载并解压
    extract_dir = download_and_extract_cvat_annotations(task_id, temp_dir)
    if not extract_dir:
        return False
    
    # 2. 查找XML
    xml_path = find_annotations_xml(extract_dir)
    if not xml_path:
        print(f"  未找到XML文件")
        return False
    
    # 3. 解析图片信息
    folder_name, image_infos = parse_images_from_xml(xml_path, task_id)
    if not image_infos:
        return False
    
    # 4. 创建目录结构
    images_dir, labels_dir = create_directories(output_root, folder_name, task_id)
    
    # 5. 复制图片
    copy_images(image_infos, images_dir)
    
    # 6. 复制标注文件
    copy_annotations(xml_path, labels_dir, task_id)
    
    return True


def main():
    """主函数"""
    print("=" * 80)
    print("CVAT多任务数据集组织器")
    print("=" * 80)
    print(f"任务ID列表: {TASK_IDS}")
    print(f"图片根目录: {IMAGE_ROOT}")
    print(f"输出根目录: {OUTPUT_ROOT}")
    print("=" * 80)
    
    # 创建输出目录
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    
    # 临时目录
    temp_dir = tempfile.mkdtemp(prefix="cvat_batch_")
    
    # 统计
    success_count = 0
    failed_count = 0
    
    try:
        # 批量处理任务
        for i, task_id in enumerate(TASK_IDS, 1):
            print(f"\n[{i}/{len(TASK_IDS)}] 处理任务 {task_id}")
            
            if process_task(task_id, OUTPUT_ROOT, temp_dir):
                success_count += 1
                print(f"  ✓ 任务 {task_id} 处理成功")
            else:
                failed_count += 1
                print(f"  ✗ 任务 {task_id} 处理失败")
    
    finally:
        # 清理临时文件
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
    
    # 结果统计
    print("\n" + "=" * 80)
    print("处理完成!")
    print("=" * 80)
    print(f"总任务数: {len(TASK_IDS)}")
    print(f"成功处理: {success_count}")
    print(f"处理失败: {failed_count}")
    print(f"输出目录: {OUTPUT_ROOT}")
    print("=" * 80)
    
    
    return success_count > 0


if __name__ == "__main__":
    main()