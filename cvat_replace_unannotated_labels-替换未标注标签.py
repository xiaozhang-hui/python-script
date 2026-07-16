"""
CVAT标注数据更新自动化流程脚本 - 直接使用外部标签进行替换
功能：下载任务的YOLO格式标注，用外部提供的标签文件替换未标注图片的标签，然后重新上传
"""

import sys
import os
import zipfile
import tempfile
import shutil
from datetime import datetime
from cvat_sdk import make_client

# 默认临时目录路径
DEFAULT_TEMP_DIR = "/mnt/tmpdatasets"
# 数据集根目录
DATASET_BASE_DIR = "/mnt/datasets/cvat_dataset"


def create_unique_temp_dir(prefix="cvat_update_"):
    """
    创建带时间戳的唯一临时目录
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(DEFAULT_TEMP_DIR, exist_ok=True)
    temp_dir = tempfile.mkdtemp(prefix=f"{prefix}{timestamp}_", dir=DEFAULT_TEMP_DIR)
    print(f"📁 创建唯一临时目录: {temp_dir}")
    return temp_dir


def get_task_labels_from_names(extracted_dir):
    """
    从obj.names文件中获取CVAT任务的标签信息（本脚本中已不再使用，但保留以供参考）
    """
    names_path = os.path.join(extracted_dir, 'obj.names')
    
    if not os.path.exists(names_path):
        print(f"❌ 错误: 未找到obj.names文件: {names_path}")
        return None
    
    try:
        with open(names_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        task_labels = {}
        for line_num, line in enumerate(lines):
            label_name = line.strip()
            if label_name:
                task_labels[line_num] = label_name
        
        print(f"✅ 从obj.names获取任务标签信息: {task_labels}")
        return task_labels
            
    except Exception as e:
        print(f"❌ 读取obj.names文件时出错: {e}")
        return None


def find_yolo_labels_dir(extracted_dir):
    """
    在解压目录中查找YOLO标签目录
    """
    obj_train_data_path = os.path.join(extracted_dir, 'obj_train_data')
    
    if not os.path.exists(obj_train_data_path) or not os.path.isdir(obj_train_data_path):
        print(f"❌ 错误: 在解压目录中未找到obj_train_data文件夹: {extracted_dir}")
        return None
    
    labels_dir = None
    for root, dirs, files in os.walk(obj_train_data_path):
        if any(f.endswith('.txt') for f in files):
            labels_dir = root
            break
    
    if labels_dir:
        label_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]
        print(f"✅ 找到YOLO标签目录: {labels_dir} (包含 {len(label_files)} 个标签文件)")
        return labels_dir
    else:
        print(f"❌ 错误: 在obj_train_data目录中未找到任何标签文件: {obj_train_data_path}")
        return None


def find_image_dir_from_yolo_data(extracted_dir):
    """
    从YOLO格式数据中查找图片目录（本脚本中已不再使用，但保留以备扩展）
    """
    train_txt_path = os.path.join(extracted_dir, 'train.txt')
    
    if not os.path.exists(train_txt_path):
        print(f"❌ 错误: 未找到train.txt文件: {train_txt_path}")
        return None
    
    try:
        print(f"📄 找到train.txt文件: {train_txt_path}")
        with open(train_txt_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        if not lines:
            print("❌ 错误: train.txt文件为空")
            return None
        
        first_image_path = lines[0].strip()
        print(f"🔍 解析图片路径: {first_image_path}")
        
        if first_image_path.startswith('data/obj_train_data/'):
            relative_path = first_image_path[len('data/obj_train_data/'):]
        else:
            print(f"❌ 错误: 图片路径不是预期的data/obj_train_data/格式: {first_image_path}")
            return None
        
        relative_dir = os.path.dirname(relative_path)
        image_dir = os.path.join(DATASET_BASE_DIR, relative_dir)
        
        if not os.path.exists(image_dir):
            print(f"❌ 错误: 图片目录不存在: {image_dir}")
            return None
        
        image_files = [f for f in os.listdir(image_dir) 
                     if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if not image_files:
            print(f"❌ 错误: 图片目录中未找到图片文件: {image_dir}")
            return None
        
        print(f"✅ 找到图片目录: {image_dir} (包含 {len(image_files)} 张图片)")
        return image_dir
            
    except Exception as e:
        print(f"❌ 解析train.txt文件失败: {e}")
        return None


def download_cvat_annotations(task_id, output_dir):
    """
    从CVAT下载指定任务的"YOLO 1.1"格式标注数据
    """
    with make_client(host="http://192.168.100.101:8080", credentials=("mengmeiye", "stmf@888")) as client:
        try:
            task = client.tasks.retrieve(task_id)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_filename = f"task_{task_id}_yolo_annotations_{timestamp}.zip"
            zip_path = os.path.join(output_dir, zip_filename)
            
            task.export_dataset(
                format_name='YOLO 1.1',
                filename=zip_path,
                include_images=False
            )
            
            print(f"✅ 成功下载任务 {task_id} 的YOLO格式标注数据: {zip_path}")
            return zip_path
            
        except Exception as e:
            print(f"❌ 下载标注数据时出错: {e}")
            return None


def extract_zip(zip_path, extract_dir):
    """
    解压ZIP文件到指定目录
    """
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print(f"✅ 成功解压文件到: {extract_dir}")
        return True
    except Exception as e:
        print(f"❌ 解压文件时出错: {e}")
        return False


def is_annotated(label_path):
    """
    检查标签文件是否已经标注（非空）
    
    Args:
        label_path: 标签文件路径
        
    Returns:
        bool: 如果文件存在且非空则返回True，否则返回False
    """
    if not os.path.exists(label_path):
        return False
    
    try:
        with open(label_path, 'r') as f:
            content = f.read().strip()
        return bool(content)  # 如果内容非空，则表示已标注
    except:
        return False


def replace_yolo_labels(original_labels_dir, new_labels_dir):
    """
    用新的YOLO标签文件替换原始标签文件
    规则：只替换未标注的图片，跳过已标注的图片
    
    Args:
        original_labels_dir: 原始标签目录（从CVAT下载解压获得）
        new_labels_dir: 外部提供的标签目录
        
    Returns:
        int: 成功替换或新创建的文件数
    """
    if not os.path.exists(original_labels_dir):
        print(f"❌ 错误：原始标签目录不存在: {original_labels_dir}")
        return 0
    
    if not os.path.exists(new_labels_dir):
        print(f"❌ 错误：新标签目录不存在: {new_labels_dir}")
        return 0
    
    new_label_files = [f for f in os.listdir(new_labels_dir) if f.endswith('.txt')]
    
    if not new_label_files:
        print("❌ 错误：新标签目录中没有找到标签文件")
        return 0
    
    replaced_count = 0
    skipped_annotated_count = 0
    empty_files_count = 0
    
    for label_file in new_label_files:
        new_label_path = os.path.join(new_labels_dir, label_file)
        original_label_path = os.path.join(original_labels_dir, label_file)
        
        try:
            # 检查原始标签文件是否已标注
            if is_annotated(original_label_path):
                skipped_annotated_count += 1
                print(f"⏭️ 跳过已标注的图片: {label_file}")
                continue
            
            with open(new_label_path, 'r') as f:
                content = f.read().strip()
            
            if content:
                # 非空文件，复制到原始目录
                shutil.copy2(new_label_path, original_label_path)
                replaced_count += 1
                print(f"✅ 替换未标注的图片: {label_file}")
            else:
                # 空文件，创建空文件
                with open(original_label_path, 'w') as f:
                    f.write('')
                empty_files_count += 1
                print(f"⚠️ 创建空标签文件: {label_file}")
                
        except Exception as e:
            print(f"⚠️ 处理标签文件 {label_file} 时出错: {e}")
    
    print(f"✅ 标签替换完成:")
    print(f"  - 替换未标注图片: {replaced_count} 个")
    print(f"  - 创建空标签文件: {empty_files_count} 个")
    print(f"  - 跳过已标注图片: {skipped_annotated_count} 个")
    
    return replaced_count + empty_files_count


def create_updated_zip(extracted_dir, original_zip_path):
    """
    创建更新后的ZIP文件
    """
    original_dir = os.path.dirname(original_zip_path)
    original_name = os.path.splitext(os.path.basename(original_zip_path))[0]
    new_zip_name = f"{original_name}_updated.zip"
    new_zip_path = os.path.join(original_dir, new_zip_name)
    
    try:
        with zipfile.ZipFile(new_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(extracted_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, extracted_dir)
                    zipf.write(file_path, arcname)
        
        print(f"✅ 成功创建更新后的ZIP文件: {new_zip_path}")
        return new_zip_path
        
    except Exception as e:
        print(f"❌ 创建ZIP文件时出错: {e}")
        return None


def upload_annotations_to_cvat(task_id, zip_path):
    """
    将更新后的标注上传到CVAT任务
    """
    with make_client(host="http://192.168.100.101:8080", credentials=("mengmeiye", "stmf@888")) as client:
        try:
            task = client.tasks.retrieve(task_id)
            task.import_annotations(format_name='YOLO 1.1', filename=zip_path)
            print(f"✅ 成功将更新后的标注上传到任务 {task_id}")
            return True
            
        except Exception as e:
            print(f"❌ 上传标注时出错: {e}")
            return False


def complete_cvat_update_workflow_detection(task_id, external_labels_dir):
    """
    完整的CVAT标注更新工作流 - 直接使用外部标签目录进行替换
    流程：
        1. 下载CVAT YOLO格式标注数据
        2. 解压数据
        3. 查找原始标签目录
        4. 用外部标签目录中的文件替换未标注图片的标签文件
        5. 打包并上传更新后的标注
    
    Args:
        task_id: CVAT任务ID
        external_labels_dir: 外部提供的标签目录（YOLO格式，文件名与图片名对应）
        
    Returns:
        bool: 流程是否成功
    """
    temp_dir = create_unique_temp_dir(prefix="cvat_direct_replace_")
    
    try:
        print("=" * 50)
        print("开始CVAT标注更新流程 - 直接使用外部标签替换未标注图片")
        print("=" * 50)
        
        # 步骤1: 下载CVAT YOLO格式标注数据
        print("\n📥 步骤1: 下载CVAT YOLO格式标注数据")
        downloaded_zip = download_cvat_annotations(task_id, temp_dir)
        if not downloaded_zip:
            print("❌ 下载失败，终止流程")
            return False
        
        # 步骤2: 解压下载的ZIP文件
        print("\n📂 步骤2: 解压标注数据")
        extract_dir = os.path.join(temp_dir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        
        if not extract_zip(downloaded_zip, extract_dir):
            print("❌ 解压失败，终止流程")
            return False
        
        # 步骤3: 查找原始标签目录
        print("\n🔍 步骤3: 查找原始标签目录")
        original_labels_dir = find_yolo_labels_dir(extract_dir)
        if not original_labels_dir:
            print("❌ 无法找到原始标签目录，终止流程")
            return False
        
        # 步骤4: 替换YOLO标签文件（只替换未标注的）
        print("\n🔄 步骤4: 使用外部标签替换未标注图片的标签文件")
        print(f"   外部标签目录: {external_labels_dir}")
        replaced_count = replace_yolo_labels(original_labels_dir, external_labels_dir)
        if replaced_count == 0:
            print("⚠️ 没有替换任何标签文件，可能所有图片都已标注或外部标签目录无匹配文件")
        else:
            print(f"✅ 成功处理 {replaced_count} 个标签文件")
        
        # 步骤5: 创建更新后的ZIP文件
        print("\n📦 步骤5: 创建更新后的ZIP文件")
        updated_zip = create_updated_zip(extract_dir, downloaded_zip)
        if not updated_zip:
            print("❌ 创建ZIP文件失败，终止流程")
            return False
        
        # 步骤6: 上传更新后的标注到CVAT
        print("\n⬆️ 步骤6: 上传更新后的标注到CVAT")
        upload_success = upload_annotations_to_cvat(task_id, updated_zip)
        if not upload_success:
            print("❌ 上传标注失败，终止流程")
            return False
        
        print("\n" + "=" * 50)
        print("✅ CVAT标注更新流程完成!")
        print("=" * 50)
        
        return True
        
    except Exception as e:
        print(f"❌ 工作流执行过程中出错: {e}")
        return False
    finally:
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"🧹 已清理临时目录: {temp_dir}")


if __name__ == "__main__":
    # 配置参数
    TASK_ID = 3642
    
    # 外部标签目录路径（请修改为实际路径）
    EXTERNAL_LABELS_DIR = "/path/to/your/external/labels/directory"
    
    # 执行完整工作流
    success = complete_cvat_update_workflow_detection(
        task_id=TASK_ID,
        external_labels_dir=EXTERNAL_LABELS_DIR
    )
    
    if success:
        print("🎉 标签替换流程执行成功！")
    else:
        print("💥 标签替换流程执行失败！")