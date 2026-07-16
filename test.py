"""
CVAT数据集导出工具（简洁版）
- 输出目录：直接使用 OUTPUT_BASE，内容仅含 images/ 和 labels/
- 临时目录：固定 /mnt/tmpdatasets，导出完成后自动删除
- 移动标注使用指定的 move_annotation_file 函数（递归查找，排除 train.txt）
"""
import os
import shutil
import zipfile
import datetime
import tempfile
from tqdm import tqdm
from cvat_sdk import make_client

# ==================== 配置 ====================
SERVER_HOST = "http://192.168.100.101:8080"
USER_NAME = "caohui"
USER_PASSWORD = "ch123456"
DATASET_BASE_DIR = "/mnt/datasets/cvat_dataset"
OUTPUT_BASE = "/mnt/caohui/test1"            # 直接作为输出目录
PROJECT_NAME = "JL_helmet"
TASK_IDS = [3707]

TEMP_DIR = "/mnt/tmpdatasets"               # 固定临时目录
# ==============================================

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def create_unique_temp_dir(prefix="cvat_export_"):
    ensure_dir(TEMP_DIR)
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    temp_dir = tempfile.mkdtemp(prefix=f"{prefix}{timestamp}_", dir=TEMP_DIR)
    return temp_dir

def extract_zipfile(zip_path, target_dir):
    with zipfile.ZipFile(zip_path, 'r') as zf:
        zf.extractall(target_dir)


def move_annotation_file(source_dir, target_dir):
    if not os.path.isdir(source_dir):
        print(f"❌ 源目录不存在: {source_dir}")
        return
    os.makedirs(target_dir, exist_ok=True)
    for root, _, files in os.walk(source_dir):
        for file in tqdm(files, desc="移动标注文件", unit="item"):
            if file.endswith('.txt'):   # 不会包含 train.txt
                shutil.move(os.path.join(root, file), os.path.join(target_dir, file))
# ---------------------------------------------

def copy_image_files(annotation_txt, target_images_dir):
    """根据 train.txt 复制图片到目标目录（扁平化）"""
    os.makedirs(target_images_dir, exist_ok=True)
    if not os.path.isfile(annotation_txt):
        print(f"❌ train.txt 不存在: {annotation_txt}")
        return

    with open(annotation_txt, 'r', encoding='utf-8') as f:
        lines = [line.strip() for line in f if line.strip()]

    prefix = 'data/obj_train_data/'
    copied = 0
    for line in tqdm(lines, desc="复制图片", unit="张"):
        if line.startswith(prefix):
            rel_path = line[len(prefix):]
        else:
            rel_path = line
        src = os.path.join(DATASET_BASE_DIR, rel_path)
        dst = os.path.join(target_images_dir, os.path.basename(line))
        if os.path.isfile(src):
            shutil.copy2(src, dst)
            copied += 1
        else:
            print(f"⚠️  源文件不存在: {src}")
    return copied

def export_tasks_directly(task_ids, output_dir, client):
    for task_id in tqdm(task_ids, desc="导出任务", unit="个"):
        print(f"\n--- 处理任务 {task_id} ---")
        try:
            task = client.tasks.retrieve(task_id)
        except Exception as e:
            print(f"❌ 无法获取任务 {task_id}: {e}")
            continue

        task_tmp = create_unique_temp_dir(prefix=f"cvat_task_{task_id}_")
        try:
            zip_path = os.path.join(task_tmp, "annotations.zip")
            task.export_dataset(format_name='YOLO 1.1',
                                filename=zip_path,
                                include_images=False)

            extract_dir = os.path.join(task_tmp, "extracted")
            os.makedirs(extract_dir, exist_ok=True)
            extract_zipfile(zip_path, extract_dir)

            obj_data = os.path.join(extract_dir, "obj_train_data")
            # 使用您指定的移动函数
            move_annotation_file(obj_data, os.path.join(output_dir, "labels"))

            train_txt = os.path.join(extract_dir, "train.txt")
            copy_image_files(train_txt, os.path.join(output_dir, "images"))

        finally:
            # 自动清理临时目录
            if os.path.exists(task_tmp):
                shutil.rmtree(task_tmp, ignore_errors=True)

def export_project_full(project_name, output_dir, client):
    # 未实现，当前使用 TASK_IDS
    print("项目导出功能未实现，请使用 TASK_IDS")

def main():
    output_dir = OUTPUT_BASE
    ensure_dir(output_dir)
    print(f"📂 输出目录: {output_dir}")

    with make_client(host=SERVER_HOST, credentials=(USER_NAME, USER_PASSWORD)) as client:
        if TASK_IDS:
            export_tasks_directly(TASK_IDS, output_dir, client)
        else:
            export_project_full(PROJECT_NAME, output_dir, client)

    images_dir = os.path.join(output_dir, "images")
    labels_dir = os.path.join(output_dir, "labels")
    img_count = sum(len(files) for _, _, files in os.walk(images_dir)) if os.path.isdir(images_dir) else 0
    lbl_count = sum(len(files) for _, _, files in os.walk(labels_dir)) if os.path.isdir(labels_dir) else 0
    print(f"图片数量:{img_count}")
    print(f"标签数量:{lbl_count}")

if __name__ == "__main__":
    main()