# ClassLabelReplacer.py - 类别标签替换器（硬编码参数版）
# 用法：直接修改下面三个参数，然后运行 python ClassLabelReplacer.py
# 凭据建议通过环境变量 CVAT_USERNAME / CVAT_PASSWORD 设置，或直接在代码中填写
import os
import zipfile
import tempfile
import shutil
from datetime import datetime
from cvat_sdk import make_client

# ================== 硬编码参数（直接修改此处） ==================
TASK_ID = 3689          # CVAT 任务 ID
OLD_LABEL = "0"          # 原始类别编号（将被替换）
NEW_LABEL = "1"          # 目标类别编号（替换后）
# =============================================================

DEFAULT_TEMP_DIR = "/mnt/tmpdatasets"

def get_credentials():
    """获取 CVAT 凭据（优先环境变量，可改为硬编码）"""
    username = os.environ.get("CVAT_USERNAME")
    password = os.environ.get("CVAT_PASSWORD")
    # 若需硬编码凭据，取消下面两行注释并填写
    if not username: username = "caohui"
    if not password: password = "ch123456"
    if not username or not password:
        raise RuntimeError(
            "请设置环境变量 CVAT_USERNAME 和 CVAT_PASSWORD\n"
            "或取消注释代码中的硬编码凭据"
        )
    return username, password

def create_unique_temp_dir(prefix="cvat_replace_"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(DEFAULT_TEMP_DIR, exist_ok=True)
    temp_dir = tempfile.mkdtemp(prefix=f"{prefix}{timestamp}_", dir=DEFAULT_TEMP_DIR)
    print(f"📁 临时目录: {temp_dir}")
    return temp_dir

def download_cvat_annotations(task_id, output_dir):
    username, password = get_credentials()
    with make_client(host="http://192.168.100.101:8080", credentials=(username, password)) as client:
        task = client.tasks.retrieve(task_id)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_filename = f"task_{task_id}_yolo_{timestamp}.zip"
        zip_path = os.path.join(output_dir, zip_filename)
        task.export_dataset(format_name='YOLO 1.1', filename=zip_path, include_images=False)
        print(f"✅ 下载成功: {zip_path}")
        return zip_path

def extract_zip(zip_path, extract_dir):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print(f"✅ 解压完成: {extract_dir}")
    return True

def find_labels_dir(extracted_dir):
    obj_train_data = os.path.join(extracted_dir, 'obj_train_data')
    if not os.path.isdir(obj_train_data):
        print("❌ 未找到 obj_train_data")
        return None
    for root, dirs, files in os.walk(obj_train_data):
        txt_files = [f for f in files if f.endswith('.txt')]
        if txt_files:
            print(f"✅ 标签目录: {root} ({len(txt_files)} 个文件)")
            return root
    print("❌ 未找到 .txt 标签文件")
    return None

def replace_class_label(directory, old_label, new_label):
    old_label = str(old_label)
    new_label = str(new_label)
    modified_files = 0
    total_replacements = 0
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.txt'):
                file_path = os.path.join(root, file)
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                updated = []
                changed = False
                for line in lines:
                    parts = line.strip().split()
                    if parts and parts[0] == old_label:
                        parts[0] = new_label
                        updated.append(' '.join(parts) + '\n')
                        changed = True
                        total_replacements += 1
                    else:
                        updated.append(line)
                if changed:
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.writelines(updated)
                    modified_files += 1
                    print(f"✅ 已更新: {file_path}")
    print(f"🎯 替换完成: {modified_files} 文件, {total_replacements} 处 ({old_label}→{new_label})")
    return modified_files

def create_updated_zip(extracted_dir, original_zip_path):
    base = os.path.splitext(original_zip_path)[0]
    new_zip = f"{base}_relabeled.zip"
    with zipfile.ZipFile(new_zip, 'w', zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(extracted_dir):
            for file in files:
                full = os.path.join(root, file)
                zf.write(full, os.path.relpath(full, extracted_dir))
    print(f"✅ 新 ZIP: {new_zip}")
    return new_zip

def upload_annotations_to_cvat(task_id, zip_path):
    username, password = get_credentials()
    with make_client(host="http://192.168.100.101:8080", credentials=(username, password)) as client:
        task = client.tasks.retrieve(task_id)
        task.import_annotations(format_name='YOLO 1.1', filename=zip_path)
        print(f"✅ 上传成功，任务 {task_id} 标注已更新")
        return True

def process(task_id, old_label, new_label):
    temp_dir = create_unique_temp_dir()
    try:
        print(f"===== 任务 {task_id} 类别替换: {old_label} → {new_label} =====")
        zip_path = download_cvat_annotations(task_id, temp_dir)
        if not zip_path: return False
        extract_dir = os.path.join(temp_dir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        if not extract_zip(zip_path, extract_dir): return False
        labels_dir = find_labels_dir(extract_dir)
        if not labels_dir: return False
        modified = replace_class_label(labels_dir, old_label, new_label)
        if modified == 0:
            print("⚠️ 未找到需要替换的标签，可能已无该类标注。")
        updated_zip = create_updated_zip(extract_dir, zip_path)
        if not updated_zip: return False
        if not upload_annotations_to_cvat(task_id, updated_zip): return False
        print("🎉 全部完成！")
        return True
    except Exception as e:
        print(f"❌ 出错: {e}")
        return False
    finally:
        if os.path.isdir(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
            print(f"🧹 已清理: {temp_dir}")

if __name__ == "__main__":
    # 直接使用脚本顶部定义的 TASK_ID, OLD_LABEL, NEW_LABEL
    if not process(TASK_ID, OLD_LABEL, NEW_LABEL):
        print("❌ 操作失败")
    else:
        print("✅ 操作成功")
