"""
CVAT 标注清除脚本 - 一键清空任务内全部标注框
用法：修改 TASK_ID 后直接运行，将清除指定任务的所有标注框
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
# 数据集根目录（用于定位标签目录，如果任务结构包含 train.txt）
DATASET_BASE_DIR = "/mnt/datasets/cvat_dataset"

def create_unique_temp_dir(prefix="cvat_clear_"):
    """创建带时间戳的唯一临时目录"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(DEFAULT_TEMP_DIR, exist_ok=True)
    temp_dir = tempfile.mkdtemp(prefix=f"{prefix}{timestamp}_", dir=DEFAULT_TEMP_DIR)
    print(f"📁 创建临时目录: {temp_dir}")
    return temp_dir

def download_cvat_annotations(task_id, output_dir):
    """从CVAT下载指定任务的 YOLO 1.1 格式标注数据"""
    with make_client(host="http://192.168.100.101:8080", credentials=("caohui", "ch123456")) as client:
        try:
            task = client.tasks.retrieve(task_id)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_filename = f"task_{task_id}_yolo_annotations_{timestamp}.zip"
            zip_path = os.path.join(output_dir, zip_filename)
            task.export_dataset(format_name='YOLO 1.1', filename=zip_path, include_images=False)
            print(f"✅ 下载成功: {zip_path}")
            return zip_path
        except Exception as e:
            print(f"❌ 下载失败: {e}")
            return None

def extract_zip(zip_path, extract_dir):
    """解压ZIP文件"""
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print(f"✅ 解压完成: {extract_dir}")
        return True
    except Exception as e:
        print(f"❌ 解压失败: {e}")
        return False

def find_yolo_labels_dir(extracted_dir):
    """
    在解压目录中查找YOLO标签目录（obj_train_data 下的 .txt 文件夹）
    """
    obj_train_data_path = os.path.join(extracted_dir, 'obj_train_data')
    if not os.path.exists(obj_train_data_path) or not os.path.isdir(obj_train_data_path):
        print(f"❌ 未找到 obj_train_data 文件夹: {extracted_dir}")
        return None

    labels_dir = None
    for root, dirs, files in os.walk(obj_train_data_path):
        if any(f.endswith('.txt') for f in files):
            labels_dir = root
            break

    if labels_dir:
        label_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]
        print(f"✅ 找到标签目录: {labels_dir} (含 {len(label_files)} 个标签文件)")
        return labels_dir
    else:
        print(f"❌ obj_train_data 内未找到 .txt 标签文件")
        return None

def clear_all_labels(labels_dir):
    """清空指定目录下所有 .txt 标签文件的内容"""
    if not os.path.exists(labels_dir):
        print(f"❌ 标签目录不存在: {labels_dir}")
        return 0

    txt_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]
    cleared = 0
    for fname in txt_files:
        file_path = os.path.join(labels_dir, fname)
        try:
            with open(file_path, 'w') as f:
                f.write('')   # 清空文件内容
            cleared += 1
        except Exception as e:
            print(f"⚠️ 清空文件 {fname} 失败: {e}")

    print(f"✅ 已清空 {cleared}/{len(txt_files)} 个标签文件")
    return cleared

def create_updated_zip(extracted_dir, original_zip_path):
    """将修改后的解压目录重新打包为ZIP"""
    original_dir = os.path.dirname(original_zip_path)
    original_name = os.path.splitext(os.path.basename(original_zip_path))[0]
    new_zip_name = f"{original_name}_cleared.zip"
    new_zip_path = os.path.join(original_dir, new_zip_name)
    try:
        with zipfile.ZipFile(new_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(extracted_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, extracted_dir)
                    zipf.write(file_path, arcname)
        print(f"✅ 已创建清除标注的ZIP: {new_zip_path}")
        return new_zip_path
    except Exception as e:
        print(f"❌ 创建ZIP失败: {e}")
        return None

def upload_annotations_to_cvat(task_id, zip_path):
    """将ZIP文件上传到CVAT任务，覆盖原有标注"""
    with make_client(host="http://192.168.100.101:8080", credentials=("mengmeiye", "stmf@888")) as client:
        try:
            task = client.tasks.retrieve(task_id)
            task.import_annotations(format_name='YOLO 1.1', filename=zip_path)
            print(f"✅ 已上传清除后的标注到任务 {task_id}")
            return True
        except Exception as e:
            print(f"❌ 上传失败: {e}")
            return False

def clear_annotations_workflow(task_id):
    """
    完整清除标注工作流：
    1. 下载当前标注
    2. 解压并清空所有标签文件
    3. 重新打包上传
    """
    temp_dir = create_unique_temp_dir()
    try:
        print("=" * 50)
        print("开始清除 CVAT 任务全部标注框")
        print("=" * 50)

        # 步骤1: 下载
        downloaded_zip = download_cvat_annotations(task_id, temp_dir)
        if not downloaded_zip:
            return False

        # 步骤2: 解压
        extract_dir = os.path.join(temp_dir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        if not extract_zip(downloaded_zip, extract_dir):
            return False

        # 步骤3: 定位标签目录
        labels_dir = find_yolo_labels_dir(extract_dir)
        if not labels_dir:
            return False

        # 步骤4: 清空所有标签文件
        cleared = clear_all_labels(labels_dir)
        if cleared == 0:
            print("⚠️ 没有标签文件被清空，任务可能已无标注")

        # 步骤5: 重新打包
        updated_zip = create_updated_zip(extract_dir, downloaded_zip)
        if not updated_zip:
            return False

        # 步骤6: 上传
        success = upload_annotations_to_cvat(task_id, updated_zip)
        if success:
            print("\n🎉 标注清除完成！该任务所有标注框已被移除。")
        return success

    except Exception as e:
        print(f"❌ 工作流执行异常: {e}")
        return False
    finally:
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"🧹 已清理临时目录: {temp_dir}")

if __name__ == "__main__":
    # 要清除标注的任务ID
    TASK_ID = 3679

    # 执行清除
    result = clear_annotations_workflow(TASK_ID)
    if result:
        print("✅ 清除成功！")
    else:
        print("❌ 清除失败，请检查日志。")
