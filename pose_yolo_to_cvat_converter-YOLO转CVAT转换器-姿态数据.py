"""
CVAT标注数据更新流程整合脚本
功能：
1. 从CVAT下载指定任务的"CVAT for images 1.1"格式数据（不包含图片）
2. 将YOLO格式的标注文件转换为CVAT XML格式并更新下载的数据
3. 将更新后的数据重新打包为ZIP格式
4. 上传更新后的标注到原CVAT任务
"""

import os
import zipfile
import tempfile
import shutil
from datetime import datetime
import math
import cv2
import xml.etree.ElementTree as ET
from xml.etree.ElementTree import Element, SubElement
from xml.dom import minidom
from cvat_sdk import Client
from cvat_sdk import make_client

# 关键点名称顺序（COCO 17点人体关键点）
KEYPOINT_NAMES = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle"
]
OCCLUSION_THRESHOLD = 0.3  # 低于此值判定为遮挡
VISIBLE_THRESHOLD = 0.7     # 高于此值判定为可见

def download_cvat_annotations(task_id, output_dir):
    """
    从CVAT下载指定任务的"CVAT for images 1.1"格式标注数据
    
    Args:
        task_id: CVAT任务ID
        output_dir: 输出目录
    
    Returns:
        zip_path: 下载的ZIP文件路径
    """
    with make_client(host="http://192.168.100.101:8080", credentials=("mengmeiye", "stmf@888")) as client:
        try:
            # 获取任务对象
            task = client.tasks.retrieve(task_id)
            
            # 生成输出文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            zip_filename = f"task_{task_id}_annotations_{timestamp}.zip"
            zip_path = os.path.join(output_dir, zip_filename)
            
            # 下载标注数据（不包含图片）
            task.export_dataset(
                format_name='CVAT for images 1.1',
                filename=zip_path,
                include_images=False
            )
            
            print(f"成功下载任务 {task_id} 的标注数据: {zip_path}")
            return zip_path
            
        except Exception as e:
            print(f"下载标注数据时出错: {e}")
            return None

def extract_zip(zip_path, extract_dir):
    """
    解压ZIP文件到指定目录
    
    Args:
        zip_path: ZIP文件路径
        extract_dir: 解压目录
    """
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)
        print(f"成功解压文件到: {extract_dir}")
        return True
    except Exception as e:
        print(f"解压文件时出错: {e}")
        return False

def get_image_size(img_path):
    """获取图片尺寸"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            # 尝试其他常见图片格式
            for ext in ['.png', '.jpeg', '.bmp']:
                new_path = os.path.splitext(img_path)[0] + ext
                if os.path.exists(new_path):
                    img = cv2.imread(new_path)
                    if img is not None:
                        return img.shape[1], img.shape[0]
            raise FileNotFoundError(f"无法读取图片: {img_path}")
        return img.shape[1], img.shape[0]  # 返回宽度、高度
    except Exception as e:
        print(f"图片读取错误: {e}")
        return None

def find_image_file(img_dir, base_name):
    """查找匹配的图片文件"""
    for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
        img_path = os.path.join(img_dir, base_name + ext)
        if os.path.exists(img_path):
            return img_path
    return None

def is_outside(x, y, box):
    """判断关键点是否在人物框外"""
    xtl, ytl, xbr, ybr = box
    return x < xtl or x > xbr or y < ytl or y > ybr

def determine_occlusion(vis_score, x_abs, y_abs, box_coords):
    """改进的遮挡判断逻辑"""
    # 如果在框外则直接标记为不可见
    if is_outside(x_abs, y_abs, box_coords):
        return "1"

    if vis_score < OCCLUSION_THRESHOLD:
        return "1"  # 明确遮挡
    elif vis_score > VISIBLE_THRESHOLD:
        return "0"  # 明确可见
    else:
        # 模糊区域：通过位置合理性二次判断
        return "1" if not is_position_plausible(x_abs, y_abs, box_coords) else "0"

def is_position_plausible(x, y, box):
    """通过位置合理性判断模糊区域的可见性"""
    xtl, ytl, xbr, ybr = box
    box_center_x = (xtl + xbr) / 2
    box_center_y = (ytl + ybr) / 2

    # 计算关键点到框中心的相对位置
    rel_x = (x - box_center_x) / (xbr - xtl)
    rel_y = (y - box_center_y) / (ybr - ytl)

    # 如果在中心区域更可能是可见的
    return math.sqrt(rel_x ** 2 + rel_y ** 2) < 0.5

def extract_filename_from_path(full_path):
    """从完整路径中提取文件名（不含扩展名）"""
    filename_with_ext = os.path.basename(full_path)
    filename = os.path.splitext(filename_with_ext)[0]
    return filename

def has_existing_annotations(image_elem):
    """检查图片元素是否已经有标注（box或skeleton）"""
    return len(image_elem.findall('box')) > 0 or len(image_elem.findall('skeleton')) > 0

def update_annotations_with_yolo(extracted_dir, yolo_txt_dir, img_dir):
    """
    使用YOLO标注更新CVAT XML标注
    
    Args:
        extracted_dir: 解压后的CVAT标注目录
        yolo_txt_dir: YOLO标签文件目录
        img_dir: 图片文件目录
    
    Returns:
        updated_xml_path: 更新后的XML文件路径
    """
    # 查找XML文件（通常在根目录或annotations子目录）
    xml_path = None
    for root, dirs, files in os.walk(extracted_dir):
        for file in files:
            if file.endswith('.xml'):
                xml_path = os.path.join(root, file)
                break
        if xml_path:
            break
    
    if not xml_path:
        print("错误: 在解压目录中未找到XML文件")
        return None
    
    # 解析现有的XML文件
    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
        print(f"成功加载XML文件: {xml_path}")
    except Exception as e:
        print(f"错误: 无法解析XML文件: {e}")
        return None

    # 创建文件名到image元素的映射
    image_elements = {}
    for image_elem in root.findall('image'):
        name_attr = image_elem.get('name', '')
        if name_attr:
            filename = extract_filename_from_path(name_attr)
            image_elements[filename] = image_elem

    processed_files = 0
    processed_objects = 0
    skipped_files = 0
    skipped_objects = 0
    not_found = 0
    already_annotated = 0

    # 处理所有YOLO标签文件
    for txt_name in sorted(os.listdir(yolo_txt_dir)):
        if not txt_name.endswith('.txt'):
            continue

        base_name = os.path.splitext(txt_name)[0]
        print(f"处理YOLO文件: {base_name}")

        # 在XML中查找对应的image元素
        if base_name not in image_elements:
            print(f"警告: 在XML中未找到对应的image元素: {base_name}")
            not_found += 1
            continue

        image_elem = image_elements[base_name]
        
        # 检查是否已经有标注
        if has_existing_annotations(image_elem):
            print(f"跳过已有标注的图片: {base_name}")
            already_annotated += 1
            continue

        # 查找图片文件
        img_path = find_image_file(img_dir, base_name)
        if img_path is None:
            print(f"警告: 未找到 {base_name} 的图片文件")
            skipped_files += 1
            continue

        # 获取图片尺寸
        size = get_image_size(img_path)
        if size is None:
            skipped_files += 1
            continue

        img_w, img_h = size

        # 处理YOLO文件
        try:
            with open(os.path.join(yolo_txt_dir, txt_name), 'r') as f:
                lines = f.readlines()
                if not lines:
                    print(f"跳过空文件: {txt_name}")
                    skipped_files += 1
                    continue

                object_count = 0
                # 处理每一行（每个对象）
                for line_num, line in enumerate(lines):
                    parts = list(map(float, line.strip().split()))
                    if len(parts) < 5 + 17 * 3:
                        print(f"跳过 {txt_name} 第{line_num}行: 数据不完整，期望至少 {5 + 17 * 3} 个值，实际 {len(parts)} 个")
                        skipped_objects += 1
                        continue

                    # 解析类别和边界框 (class, x_center, y_center, width, height)
                    class_id = int(parts[0])
                    x_center, y_center, w, h = parts[1:5]

                    # 转换为绝对坐标
                    xtl = (x_center - w / 2) * img_w
                    ytl = (y_center - h / 2) * img_h
                    xbr = (x_center + w / 2) * img_w
                    ybr = (y_center + h / 2) * img_h
                    box_coords = (xtl, ytl, xbr, ybr)

                    # 验证边界框有效性
                    if xtl >= xbr or ytl >= ybr:
                        print(f"跳过 {txt_name} 第{line_num}行: 无效边界框 (xtl={xtl:.2f} >= xbr={xbr:.2f} 或 ytl={ytl:.2f} >= ybr={ybr:.2f})")
                        skipped_objects += 1
                        continue

                    # 根据类别ID确定标签名称
                    if class_id == 0:
                        label_name = "person"
                    elif class_id == 1:
                        label_name = "smoke"
                    else:
                        label_name = f"class_{class_id}"

                    # 添加box元素
                    box_elem = SubElement(image_elem, "box", {
                        "label": label_name,
                        "xtl": f"{xtl:.2f}",
                        "ytl": f"{ytl:.2f}",
                        "xbr": f"{xbr:.2f}",
                        "ybr": f"{ybr:.2f}",
                        "occluded": "0",
                        "z_order": str(object_count)
                    })

                    # 如果是人物类别，添加关键点
                    if class_id == 0:
                        # 添加skeleton元素
                        skeleton_elem = SubElement(image_elem, "skeleton", {
                            "label": "正面", 
                            "z_order": str(object_count)
                        })

                        # 解析关键点
                        for i in range(17):
                            x, y, vis = parts[5 + i * 3: 8 + i * 3]
                            x_abs = x * img_w
                            y_abs = y * img_h
                            occluded = determine_occlusion(vis, x_abs, y_abs, box_coords)
                            
                            SubElement(skeleton_elem, "points", {
                                "label": KEYPOINT_NAMES[i],
                                "points": f"{x_abs:.2f},{y_abs:.2f}",
                                "occluded": occluded,
                                "outside": occluded
                            })

                    object_count += 1
                    processed_objects += 1

                if object_count > 0:
                    processed_files += 1
                    print(f"成功添加 {object_count} 个对象到: {base_name}")
                else:
                    skipped_files += 1

        except Exception as e:
            print(f"处理 {txt_name} 时出错: {e}")
            skipped_files += 1

    # 保存更新后的XML文件
    try:
        # 美化XML格式
        xml_str = ET.tostring(root, encoding='utf-8')
        parsed_xml = minidom.parseString(xml_str)
        pretty_xml = parsed_xml.toprettyxml(indent="  ", encoding='utf-8')
        
        with open(xml_path, 'wb') as f:
            f.write(pretty_xml)
        
        print(f"\nYOLO转换完成统计:")
        print(f"- 成功处理文件: {processed_files} 个")
        print(f"- 成功处理对象: {processed_objects} 个")
        print(f"- 跳过文件: {skipped_files} 个")
        print(f"- 跳过对象: {skipped_objects} 个")
        print(f"- 未找到对应XML元素: {not_found} 个")
        print(f"- 已有标注跳过: {already_annotated} 个")
        
        return xml_path
        
    except Exception as e:
        print(f"保存XML文件时出错: {e}")
        return None

def create_updated_zip(extracted_dir, original_zip_path):
    """
    创建更新后的ZIP文件
    
    Args:
        extracted_dir: 包含更新后XML文件的解压目录
        original_zip_path: 原始ZIP文件路径
    
    Returns:
        new_zip_path: 新ZIP文件路径
    """
    # 生成新的ZIP文件名
    original_dir = os.path.dirname(original_zip_path)
    original_name = os.path.splitext(os.path.basename(original_zip_path))[0]
    new_zip_name = f"{original_name}_updated.zip"
    new_zip_path = os.path.join(original_dir, new_zip_name)
    
    try:
        # 创建新的ZIP文件
        with zipfile.ZipFile(new_zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            # 遍历解压目录，将所有文件添加到ZIP中
            for root, dirs, files in os.walk(extracted_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    # 在ZIP中保持相对路径
                    arcname = os.path.relpath(file_path, extracted_dir)
                    zipf.write(file_path, arcname)
        
        print(f"成功创建更新后的ZIP文件: {new_zip_path}")
        return new_zip_path
        
    except Exception as e:
        print(f"创建ZIP文件时出错: {e}")
        return None

def upload_annotations_to_cvat(task_id, zip_path):
    """
    将更新后的标注上传到CVAT任务
    
    Args:
        task_id: CVAT任务ID
        zip_path: 包含更新后标注的ZIP文件路径
    """
    with make_client(host="http://192.168.100.101:8080", credentials=("mengmeiye", "stmf@888")) as client:
        try:
            # 获取任务对象
            task = client.tasks.retrieve(task_id)
            
            # 上传更新后的标注
            task.import_annotations(format_name='CVAT 1.1', filename=zip_path)
            
            print(f"成功将更新后的标注上传到任务 {task_id}")
            
        except Exception as e:
            print(f"上传标注时出错: {e}")

def complete_cvat_update_workflow(task_id, yolo_txt_dir, img_dir, temp_dir=None):
    """
    完整的CVAT标注更新工作流
    
    Args:
        task_id: CVAT任务ID
        yolo_txt_dir: YOLO标签文件目录
        img_dir: 图片文件目录
        temp_dir: 临时目录（可选）
    """
    # 创建临时目录（如果未提供）
    if temp_dir is None:
        temp_dir = tempfile.mkdtemp(prefix="cvat_update_")
    
    # 确保临时目录存在
    os.makedirs(temp_dir, exist_ok=True)
    
    try:
        print("=" * 50)
        print("开始CVAT标注更新流程")
        print("=" * 50)
        
        # 步骤1: 从CVAT下载标注数据
        print("\n步骤1: 下载CVAT标注数据")
        downloaded_zip = download_cvat_annotations(task_id, temp_dir)
        if not downloaded_zip:
            print("下载失败，终止流程")
            return False
        
        # 步骤2: 解压下载的ZIP文件
        print("\n步骤2: 解压标注数据")
        extract_dir = os.path.join(temp_dir, "extracted")
        os.makedirs(extract_dir, exist_ok=True)
        
        if not extract_zip(downloaded_zip, extract_dir):
            print("解压失败，终止流程")
            return False
        
        # 步骤3: 使用YOLO标注更新XML文件
        print("\n步骤3: 使用YOLO标注更新XML")
        updated_xml = update_annotations_with_yolo(extract_dir, yolo_txt_dir, img_dir)
        if not updated_xml:
            print("YOLO标注更新失败，终止流程")
            return False
        
        # 步骤4: 创建更新后的ZIP文件
        print("\n步骤4: 创建更新后的ZIP文件")
        updated_zip = create_updated_zip(extract_dir, downloaded_zip)
        if not updated_zip:
            print("创建ZIP文件失败，终止流程")
            return False
        
        # 步骤5: 上传更新后的标注到CVAT
        print("\n步骤5: 上传更新后的标注到CVAT")
        upload_annotations_to_cvat(task_id, updated_zip)
        
        print("\n" + "=" * 50)
        print("CVAT标注更新流程完成!")
        print("=" * 50)
        
        return True
        
    except Exception as e:
        print(f"工作流执行过程中出错: {e}")
        return False
    finally:
        # 清理临时目录（可选，调试时可注释掉）
        shutil.rmtree(temp_dir, ignore_errors=True)
        #print(f"临时文件保存在: {temp_dir}")

if __name__ == "__main__":
    # 配置参数
    TASK_ID = 3296  # 替换为你的CVAT任务ID
    YOLO_TXT_DIR = "/mnt/tmpdatasets/吸烟视频/imgs/7/labels"  # YOLO标签文件目录
    IMG_DIR = "/mnt/datasets/cvat_dataset/Keypoints/ND_smoke_08"  # 图片文件目录
    
    
    TEMP_DIR = "/mnt/tmpdatasets/cvat_update"  # 临时目录（可选）不用修改
    
    # 执行完整工作流
    complete_cvat_update_workflow(
        task_id=TASK_ID,
        yolo_txt_dir=YOLO_TXT_DIR,
        img_dir=IMG_DIR,
        temp_dir=TEMP_DIR
    )