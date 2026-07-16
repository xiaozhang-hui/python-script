"""
CVAT标注数据更新完整自动化流程脚本 - 多模型支持版本（使用obj.names进行类别映射）
修复：只对未标注的图片进行替换，跳过已标注的图片
增加NMS参数：iou_threshold
"""
import sys
import os
import zipfile
import tempfile
import shutil
from datetime import datetime
import cv2
from cvat_sdk import make_client

# 设置环境变量来抑制详细输出
os.environ['YOLO_VERBOSE'] = 'False'

# 默认临时目录路径
DEFAULT_TEMP_DIR = "/mnt/tmpdatasets"
# 数据集根目录
DATASET_BASE_DIR = "/mnt/datasets/cvat_dataset"

# 尝试导入YOLOv8
try:
    yolov8_path = "/mnt/code/ultralytics"
    if yolov8_path not in sys.path:
        sys.path.insert(0, yolov8_path)
    from ultralytics import YOLO as YOLOv8
    YOLOv8_AVAILABLE = True
    print("✅ YOLOv8 可用")
except ImportError as e:
    print("⚠️ YOLOv8 不可用，将使用YOLOv5")
    YOLOv8_AVAILABLE = False

# 尝试导入YOLOv5
try:
    yolov5_path = "/mnt/code/yolov5"
    if yolov5_path not in sys.path:
        sys.path.insert(0, yolov5_path)
    import torch
    import numpy as np
    
    # 修复PyTorch 2.6+兼容性问题
    if hasattr(torch, 'serialization') and hasattr(torch.serialization, 'add_safe_globals'):
        try:
            from models.yolo import DetectionModel
            torch.serialization.add_safe_globals([DetectionModel])
            print("✅ 已添加安全全局变量以兼容PyTorch 2.6+")
        except ImportError:
            print("⚠️ 无法导入DetectionModel，将使用weights_only=False")
    
    from models.common import DetectMultiBackend
    from utils.general import (check_img_size, non_max_suppression, scale_boxes)
    from utils.torch_utils import select_device
    from utils.augmentations import letterbox
    YOLOv5_AVAILABLE = True
    print("✅ YOLOv5 可用")
except ImportError as e:
    print("⚠️ YOLOv5 不可用")
    YOLOv5_AVAILABLE = False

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
    从obj.names文件中获取CVAT任务的标签信息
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

def analyze_model_class_names(model_class_names):
    """
    分析模型类别名称的类型
    """
    if not model_class_names:
        return {"has_semantic_names": False, "is_numeric_only": False, "class_count": 0}
    
    semantic_names_count = 0
    numeric_only_count = 0
    
    for class_id, class_name in model_class_names.items():
        if isinstance(class_name, str) and class_name.isdigit():
            numeric_only_count += 1
        elif isinstance(class_name, int):
            numeric_only_count += 1
        else:
            semantic_names_count += 1
    
    total_classes = len(model_class_names)
    has_semantic_names = semantic_names_count > 0
    is_numeric_only = numeric_only_count == total_classes
    
    result = {
        "has_semantic_names": has_semantic_names,
        "is_numeric_only": is_numeric_only,
        "semantic_names_count": semantic_names_count,
        "numeric_only_count": numeric_only_count,
        "class_count": total_classes
    }
    
    print(f"🔍 模型类别分析:")
    print(f"  - 总类别数: {total_classes}")
    print(f"  - 语义类别数: {semantic_names_count}")
    print(f"  - 数字类别数: {numeric_only_count}")
    print(f"  - 是否有语义名称: {has_semantic_names}")
    print(f"  - 是否纯数字类别: {is_numeric_only}")
    
    return result

def create_label_mapping(model_class_names, task_labels):
    """
    创建模型类别到任务标签的映射
    """
    if not model_class_names or not task_labels:
        print("❌ 错误: 无法创建标签映射，模型类别或任务标签为空")
        return None
    
    analysis = analyze_model_class_names(model_class_names)
    
    mapping = {}
    unmatched_classes = []
    
    print("🔀 创建类别映射:")
    
    if analysis["has_semantic_names"]:
        print("📝 使用语义名称进行映射")
        task_name_to_id = {name: label_id for label_id, name in task_labels.items()}
        
        for model_id, model_name in model_class_names.items():
            if isinstance(model_name, str) and model_name.isdigit():
                print(f"  ⚠️ 跳过数字类别 '{model_name}' (将在后续处理)")
                continue
                
            if model_name in task_name_to_id:
                task_id = task_name_to_id[model_name]
                mapping[model_id] = task_id
                print(f"  ✅ 模型类别 '{model_name}' (ID:{model_id}) -> 任务标签 '{model_name}' (ID:{task_id})")
            else:
                unmatched_classes.append(f"{model_name}(ID:{model_id})")
                print(f"  ❌ 模型类别 '{model_name}' 在任务标签中未找到对应项")
    
    if analysis["is_numeric_only"] or (not analysis["has_semantic_names"] and analysis["numeric_only_count"] > 0):
        print("🔢 使用数字索引进行映射")
        for model_id, model_name in model_class_names.items():
            if isinstance(model_name, str) and model_name.isdigit():
                numeric_id = int(model_name)
            elif isinstance(model_name, int):
                numeric_id = model_name
            else:
                continue
            
            if numeric_id in task_labels:
                mapping[model_id] = numeric_id
                task_name = task_labels[numeric_id]
                print(f"  ✅ 模型类别 ID{model_id} -> 任务标签 '{task_name}' (ID:{numeric_id})")
            else:
                unmatched_classes.append(f"ID{model_id}(数字:{numeric_id})")
                print(f"  ❌ 模型类别 ID{model_id} (数字:{numeric_id}) 超出任务标签范围")
    
    if analysis["has_semantic_names"] and analysis["numeric_only_count"] > 0:
        print("🔄 处理混合类别中的数字类别")
        for model_id, model_name in model_class_names.items():
            if model_id in mapping:
                continue
                
            if isinstance(model_name, str) and model_name.isdigit():
                numeric_id = int(model_name)
                if numeric_id in task_labels:
                    mapping[model_id] = numeric_id
                    task_name = task_labels[numeric_id]
                    print(f"  ✅ 模型数字类别 '{model_name}' (ID:{model_id}) -> 任务标签 '{task_name}' (ID:{numeric_id})")
                else:
                    unmatched_classes.append(f"数字类别'{model_name}'(ID:{model_id})")
                    print(f"  ❌ 模型数字类别 '{model_name}' (ID:{model_id}) 超出任务标签范围")
    
    if unmatched_classes:
        print(f"⚠️ 警告: {len(unmatched_classes)} 个模型类别在任务中未找到匹配: {unmatched_classes}")
    
    if not mapping:
        print("❌ 错误: 没有找到任何匹配的类别映射")
        return None
    
    print(f"✅ 映射完成: 成功映射 {len(mapping)} 个类别")
    return mapping

def apply_label_mapping(labels_dir, label_mapping):
    """
    应用标签映射，将模型输出的类别ID转换为任务标签ID
    """
    if not os.path.exists(labels_dir):
        print(f"❌ 错误: 标签目录不存在: {labels_dir}")
        return 0
    
    processed_files = 0
    total_mappings = 0
    skipped_lines = 0
    
    for label_file in os.listdir(labels_dir):
        if not label_file.endswith('.txt'):
            continue
            
        label_path = os.path.join(labels_dir, label_file)
        updated_lines = []
        
        try:
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    old_class_id = int(float(parts[0]))
                    
                    if old_class_id in label_mapping:
                        new_class_id = label_mapping[old_class_id]
                        parts[0] = str(new_class_id)
                        updated_lines.append(' '.join(parts) + '\n')
                        total_mappings += 1
                    else:
                        skipped_lines += 1
                        print(f"    ⚠️ 跳过未映射的类别ID: {old_class_id} (文件: {label_file})")
            
            with open(label_path, 'w') as f:
                f.writelines(updated_lines)
                
            processed_files += 1
            
        except Exception as e:
            print(f"⚠️ 处理文件 {label_file} 时出错: {e}")
    
    print(f"✅ 标签映射完成: 处理 {processed_files} 个文件，应用 {total_mappings} 个映射，跳过 {skipped_lines} 行")
    return processed_files

def detect_model_type(model_path):
    if not os.path.exists(model_path):
        return "unknown"
    
    try:
        with open(model_path, 'rb') as f:
            header = f.read(200)    # 读取更多字节
    
        # 先检查是否有 ultralytics 字样（YOLOv8 的模型结构会包含）
        if b'ultralytics' in header:
            print("✅ 检测为 YOLOv8 模型")
            return "yolov8"
        
        # 再检查是否是 pickle 格式（可能是 YOLOv5）
        if b'pkl' in header or b'pickle' in header:
            print("📁 检测为 PyTorch pickle 格式（推测为 YOLOv5）")
            return "yolov5"
    
    except Exception as e:
        print(f"⚠️ 文件头分析失败: {e}")
    
    return "unknown"

def get_model_class_names(model_path, model_type):
    """
    获取模型的类别名称列表
    """
    try:
        if model_type == "yolov8" and YOLOv8_AVAILABLE:
            model = YOLOv8(model_path)
            if hasattr(model, 'names') and model.names:
                class_names = model.names
                print(f"✅ 获取YOLOv8模型类别: {len(class_names)} 个类别")
                for i, name in class_names.items():
                    print(f"  - {i}: {name}")
                return class_names
        
        elif model_type == "yolov5" and YOLOv5_AVAILABLE:
            try:
                model = torch.load(model_path, map_location='cpu', weights_only=False)
            except Exception as e:
                print(f"⚠️ 使用weights_only=False加载失败: {e}")
                try:
                    model = torch.load(model_path, map_location='cpu')
                except Exception as e2:
                    print(f"❌ 传统加载方式也失败: {e2}")
                    return None
            
            if 'model' in model:
                if hasattr(model['model'], 'names') and model['model'].names:
                    class_names = model['model'].names
                    print(f"✅ 获取YOLOv5模型类别: {len(class_names)} 个类别")
                    for i, name in enumerate(class_names):
                        print(f"  - {i}: {name}")
                    return {i: name for i, name in enumerate(class_names)}
                elif hasattr(model['model'], 'module_dict'):
                    module_dict = model['model'].module_dict
                    if 'names' in module_dict:
                        class_names = module_dict['names']
                        print(f"✅ 获取YOLOv5模型类别: {len(class_names)} 个类别")
                        for i, name in enumerate(class_names):
                            print(f"  - {i}: {name}")
                        return {i: name for i, name in enumerate(class_names)}
        
        print("⚠️ 警告: 无法从模型获取类别名称")
        return None
        
    except Exception as e:
        print(f"❌ 获取模型类别时出错: {e}")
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
    从YOLO格式数据中查找图片目录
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

def run_yolov8_detection(image_dir, model_path, output_dir, conf_threshold=0.25, iou_threshold=0.7, target_classes=None):
    """
    使用YOLOv8检测模型对图片进行预测生成标签（保留所有检测框），支持NMS IoU阈值控制
    """
    print("🚀 使用 YOLOv8 进行检测（保留所有检测框）...")
    print(f"   NMS IoU 阈值: {iou_threshold}")
    
    import cv2
    import numpy as np
    from tqdm import tqdm
    from ultralytics import YOLO
    
    labels_dir = os.path.join(output_dir, "predict", "labels")
    os.makedirs(labels_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(image_dir) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    total_images = len(image_files)
    
    if total_images == 0:
        print("❌ 未找到图片文件")
        return None
    
    print(f"📸 发现 {total_images} 张待处理图片")
    
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return None
    
    processed_count = 0
    for img_name in tqdm(image_files, desc="YOLOv8 预测进度", unit="张"):
        img_path = os.path.join(image_dir, img_name)
        
        try:
            results = model.predict(
                source=img_path,
                conf=conf_threshold,
                iou=iou_threshold,          # 应用NMS IoU阈值
                classes=target_classes,
                save=False,
                save_txt=False,
                save_conf=False,
                verbose=False
            )
        except Exception as e:
            print(f"⚠️ 预测失败 {img_name}: {e}")
            label_path = os.path.join(labels_dir, os.path.splitext(img_name)[0] + ".txt")
            with open(label_path, 'w') as f:
                pass
            continue
        
        img = cv2.imread(img_path)
        if img is None:
            print(f"⚠️ 无法读取图像 {img_name}，跳过")
            continue
        height, width = img.shape[:2]
        
        boxes = results[0].boxes
        label_path = os.path.join(labels_dir, os.path.splitext(img_name)[0] + ".txt")
        
        if boxes is not None and len(boxes) > 0:
            # 获取所有检测框
            all_boxes = boxes  # boxes 对象包含所有检测到的框
            # 提取坐标、置信度、类别
            xyxy = all_boxes.xyxy.cpu().numpy()   # (N,4)
            confs = all_boxes.conf.cpu().numpy()   # (N,)
            clss = all_boxes.cls.cpu().numpy()     # (N,)
            
            with open(label_path, 'w') as f:
                for i in range(len(xyxy)):
                    x1, y1, x2, y2 = xyxy[i]
                    cls = int(clss[i])
                    # YOLO格式归一化坐标
                    x_center = (x1 + x2) / (2 * width)
                    y_center = (y1 + y2) / (2 * height)
                    w = (x2 - x1) / width
                    h = (y2 - y1) / height
                    f.write(f"{cls} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
        else:
            # 无检测框，创建空文件
            with open(label_path, 'w') as f:
                pass
        
        processed_count += 1
    
    print(f"✅ YOLOv8 处理完成: {processed_count}/{total_images} 张图片")
    print(f"📁 标签保存至: {labels_dir}")
    
    return labels_dir if os.path.exists(labels_dir) else None

def run_yolov5_detection(image_dir, model_path, output_dir, conf_threshold=0.25, iou_threshold=0.45, target_classes=None):
    """
    使用YOLOv5检测模型对图片进行预测生成标签，支持NMS IoU阈值控制
    """
    print("🚀 使用 YOLOv5 进行检测...")
    print(f"   NMS IoU 阈值: {iou_threshold}")
    
    # 导入 tqdm
    from tqdm import tqdm
    
    try:
        device = select_device('0')
        model = DetectMultiBackend(model_path, device=device, dnn=False, data=None, fp16=False)
        stride = model.stride
        imgsz = check_img_size(640, s=stride)
        model.eval()

        labels_dir = os.path.join(output_dir, "predict", "labels")
        os.makedirs(labels_dir, exist_ok=True)

        image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        processed_count = 0

        # 使用 tqdm 显示进度条
        for image_file in tqdm(image_files, desc="YOLOv5 预测进度", unit="张"):
            image_path = os.path.join(image_dir, image_file)
            img0 = cv2.imread(image_path)
            if img0 is None:
                continue

            # 预处理
            img = letterbox(img0, imgsz, stride=stride)[0]
            img = img[:, :, ::-1].transpose(2, 0, 1)
            img = np.ascontiguousarray(img)
            img = torch.from_numpy(img).to(device)
            img = img.float() / 255.0
            if img.ndimension() == 3:
                img = img.unsqueeze(0)

            with torch.no_grad():
                pred = model(img)[0]

            # 使用传入的 iou_threshold 进行 NMS
            pred = non_max_suppression(pred, conf_threshold, iou_threshold, classes=target_classes)

            label_file = os.path.splitext(image_file)[0] + '.txt'
            label_path = os.path.join(labels_dir, label_file)

            with open(label_path, 'w') as f:
                for det in pred:
                    if det is not None and len(det):
                        det[:, :4] = scale_boxes(img.shape[2:], det[:, :4], img0.shape).round()
                        for *xyxy, conf, cls in det:
                            x_center = (xyxy[0] + xyxy[2]) / 2 / img0.shape[1]
                            y_center = (xyxy[1] + xyxy[3]) / 2 / img0.shape[0]
                            width = (xyxy[2] - xyxy[0]) / img0.shape[1]
                            height = (xyxy[3] - xyxy[1]) / img0.shape[0]
                            f.write(f"{int(cls)} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

            processed_count += 1

        print(f"✅ YOLOv5 处理完成: {processed_count}/{len(image_files)} 张图片")
        return labels_dir
        
    except Exception as e:
        print(f"❌ YOLOv5预测过程中出错: {e}")
        return None

def run_yolo_detection(image_dir, model_path, output_dir, conf_threshold=0.25, iou_threshold=0.45, target_classes=None):
    """
    使用YOLO检测模型对图片进行预测生成标签（统一接口，支持NMS参数）
    """
    print("=" * 50)
    print("开始YOLO检测模型预测")
    print(f"Conf 阈值: {conf_threshold}, NMS IoU 阈值: {iou_threshold}")
    print("=" * 50)
    
    if not os.path.exists(model_path):
        print(f"❌ 错误：模型文件不存在 {model_path}")
        return None
    
    if not os.path.exists(image_dir):
        print(f"❌ 错误：图片目录不存在 {image_dir}")
        return None
    
    model_type = detect_model_type(model_path)
    class_names = get_model_class_names(model_path, model_type)
    
    image_files = [f for f in os.listdir(image_dir) 
                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    total_images = len(image_files)
    
    if total_images == 0:
        print("❌ 错误：未找到图片文件")
        return None
    
    print(f"📸 发现 {total_images} 张待处理图片")
    print(f"🔧 使用模型: {model_type.upper()}")
    
    if target_classes and class_names:
        target_names = [class_names.get(i, f"未知类别_{i}") for i in target_classes]
        print(f"🎯 检测类别: {target_names}")
    elif class_names:
        print(f"🎯 模型包含 {len(class_names)} 个类别，将检测所有类别")
    else:
        print("🎯 将检测模型输出的所有类别")
    
    if model_type == "yolov8" and YOLOv8_AVAILABLE:
        labels_dir = run_yolov8_detection(image_dir, model_path, output_dir, conf_threshold, iou_threshold, target_classes)
    elif model_type == "yolov5" and YOLOv5_AVAILABLE:
        labels_dir = run_yolov5_detection(image_dir, model_path, output_dir, conf_threshold, iou_threshold, target_classes)
    else:
        print(f"❌ 不支持的模型类型或模型不可用: {model_type}")
        return None
    
    if labels_dir and os.path.exists(labels_dir):
        label_files = [f for f in os.listdir(labels_dir) if f.endswith('.txt')]
        print(f"✅ {model_type.upper()}预测完成！生成 {len(label_files)} 个标签文件")
        return labels_dir
    else:
        print(f"❌ {model_type.upper()}预测未生成标签文件")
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
    修改：只替换未标注的图片，跳过已标注的图片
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

def complete_cvat_update_workflow_detection(task_id, model_path, target_classes=None, conf_threshold=0.25, iou_threshold=0.45):
    """
    完整的CVAT标注更新工作流 - 使用obj.names进行类别映射
    修改：只对未标注的图片进行替换
    新增 iou_threshold 参数用于控制NMS
    """
    temp_dir = create_unique_temp_dir(prefix="cvat_detection_")
    
    try:
        print("=" * 50)
        print("开始CVAT标注更新完整流程 - 只更新未标注的图片")
        print(f"Conf阈值: {conf_threshold}, NMS IoU阈值: {iou_threshold}")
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
        
        # 步骤3: 从obj.names文件中获取任务标签信息
        print("\n🏷️  步骤3: 从obj.names获取任务标签信息")
        task_labels = get_task_labels_from_names(extract_dir)
        if not task_labels:
            print("❌ 无法获取任务标签信息，终止流程")
            return False
        
        # 步骤4: 查找图片目录
        print("\n🖼️ 步骤4: 查找图片目录")
        img_dir = find_image_dir_from_yolo_data(extract_dir)
        if not img_dir:
            print("❌ 无法找到图片目录，终止流程")
            return False
        
        # 步骤5: 运行YOLO检测模型生成标签（传递NMS参数）
        print("\n🔍 步骤5: 运行YOLO检测模型预测")
        yolo_output_dir = temp_dir
        yolo_labels_dir = run_yolo_detection(img_dir, model_path, yolo_output_dir, conf_threshold, iou_threshold, target_classes)
        if not yolo_labels_dir:
            print("❌ YOLO预测失败，终止流程")
            return False
        
        # 步骤6: 创建并应用类别映射
        print("\n🔄 步骤6: 创建并应用类别映射")
        model_type = detect_model_type(model_path)
        model_class_names = get_model_class_names(model_path, model_type)
        
        if not model_class_names:
            print("❌ 无法获取模型类别信息，终止流程")
            return False
        
        label_mapping = create_label_mapping(model_class_names, task_labels)
        if not label_mapping:
            print("❌ 无法创建类别映射，终止流程")
            return False
        
        mapped_files = apply_label_mapping(yolo_labels_dir, label_mapping)
        if mapped_files == 0:
            print("❌ 类别映射失败，终止流程")
            return False
        
        # 步骤7: 替换YOLO标签文件（只替换未标注的）
        print("\n🔄 步骤7: 替换YOLO标签文件（只替换未标注的）")
        original_labels_dir = find_yolo_labels_dir(extract_dir)
        if not original_labels_dir:
            print("❌ 无法找到原始标签目录，终止流程")
            return False
        
        replaced_count = replace_yolo_labels(original_labels_dir, yolo_labels_dir)
        if replaced_count == 0:
            print("⚠️ 没有替换任何标签文件，可能所有图片都已标注")
        
        # 步骤8: 创建更新后的ZIP文件
        print("\n📦 步骤8: 创建更新后的ZIP文件")
        updated_zip = create_updated_zip(extract_dir, downloaded_zip)
        if not updated_zip:
            print("❌ 创建ZIP文件失败，终止流程")
            return False
        
        # 步骤9: 上传更新后的标注到CVAT
        print("\n⬆️ 步骤9: 上传更新后的标注到CVAT")
        upload_success = upload_annotations_to_cvat(task_id, updated_zip)
        if not upload_success:
            print("❌ 上传标注失败，终止流程")
            return False
        
        print("\n" + "=" * 50)
        print("✅ CVAT标注更新完整流程完成!")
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
    TASK_ID = 3707
    
    # 模型路径
    MODEL_PATH = "/mnt/code/trtiton_to_infer/models/HelmetDet_YOLOv5m-7.0_640-b1-fp32_20250616-1.pt"
    
    # 执行完整工作流，可在此调整 conf_threshold 和 iou_threshold
    success = complete_cvat_update_workflow_detection(
        task_id=TASK_ID,
        model_path=MODEL_PATH,
        target_classes=None,
        conf_threshold=0.25,
        iou_threshold=0.45           # NMS IoU 阈值，可按需修改
    )
    
    if success:
        print("🎉 使用obj.names进行类别映射的检测预标注流程执行成功！")
    else:
        print("💥 使用obj.names进行类别映射的检测预标注流程执行失败！")