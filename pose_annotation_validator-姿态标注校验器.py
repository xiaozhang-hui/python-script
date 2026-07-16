# pose_annotation_validator-姿态标注校验器.py (最终修正版本)
"""
功能说明：
本脚本用于自动下载CVAT标注数据并校验导出的XML标注文件，主要功能包括：
1. 根据task ID自动从CVAT下载图像和标注数据
2. 创建带时间戳的唯一临时目录避免数据混合
3. 直接使用XML中的图像尺寸信息，无需读取实际图像文件
4. 解析XML标注文件为结构化数据
5. 检测标注数量一致性（检测框与骨架标注数量匹配）
6. 验证关键点位置有效性（是否在对应检测框内)
7. 检查坐标格式正确性
8. 检查骨架标注质量（有效关键点数量阈值=3）
9. 生成详细的标注错误报告
10. 自动清理临时文件

修正说明：
- 修正了匹配逻辑：只有当检测框和骨架标注数量不相等时才报告数量不匹配
- 修正了质量检查逻辑：质量差的骨架标注不会错误触发数量不匹配警告
- 完全移除了z_order相关的所有检查逻辑
- 直接使用IoU匹配所有box和skeleton
- z_order值不再影响数据验证
- 修正了skeleton数量检测问题
- 添加自动下载CVAT数据功能
- 使用带时间戳的唯一临时目录
- 直接使用XML中的图像尺寸，无需读取图像文件
- 新增骨架标注质量检查（有效关键点数量阈值=3）
- 移除API备用方式，只使用CVAT SDK
- 自动清理临时目录
- 确定解压后只有annotations.xml一个文件
"""

import os
import json
import xmltodict
from scipy.optimize import linear_sum_assignment
import numpy as np
import tempfile
import zipfile
import shutil
from datetime import datetime


class CVATDataDownloader:
    """
    CVAT数据下载器，用于自动下载指定task的图像和标注数据
    """

    def __init__(self, base_url, username, password, tmp_base="/mnt/tmpdatasets"):
        """
        初始化CVAT下载器

        参数:
            base_url (str): CVAT服务器基础URL
            username (str): CVAT用户名
            password (str): CVAT密码
            tmp_base (str): 临时目录基础路径
        """
        self.base_url = base_url.rstrip('/')
        self.username = username
        self.password = password
        self.tmp_base = tmp_base

        # 创建基础临时目录
        os.makedirs(self.tmp_base, exist_ok=True)

    def download_task_data(self, task_id, format_name="CVAT for images 1.1"):
        """
        下载指定task的数据

        参数:
            task_id (int): CVAT task ID
            format_name (str): 导出格式名称

        返回:
            tuple: (临时目录路径, 标注文件路径)
        """
        # 创建带时间戳的唯一临时目录
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        temp_dir = tempfile.mkdtemp(prefix=f"task_{task_id}_{timestamp}_", dir=self.tmp_base)
        print(f"📁 创建临时目录: {temp_dir}")

        try:
            # 使用CVAT Python SDK
            from cvat_sdk import make_client
            
            # 创建客户端连接
            with make_client(self.base_url, credentials=(self.username, self.password)) as client:
                print(f"🔗 连接到CVAT服务器: {self.base_url}")
                
                # 获取任务对象
                task = client.tasks.retrieve(task_id)
                print(f"✅ 获取任务信息成功: {task.name}")
                
                # 生成ZIP文件路径
                zip_filename = f"task_{task_id}_annotations.zip"
                zip_path = os.path.join(temp_dir, zip_filename)
                
                # 下载标注数据（不包含图片）
                print(f"📥 下载标注数据...")
                task.export_dataset(
                    format_name=format_name,
                    filename=zip_path,
                    include_images=False
                )
                
                print(f"✅ 标注数据下载完成: {zip_path}")
                
                # 解压ZIP文件
                print(f"📦 解压文件...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(temp_dir)
                
                print(f"✅ 文件解压完成")
                
                # 直接使用annotations.xml路径
                annotation_file = os.path.join(temp_dir, 'annotations.xml')
                
                if not os.path.exists(annotation_file):
                    raise Exception(f"未找到标注文件: {annotation_file}")

                print(f"✅ 找到标注文件: {annotation_file}")
                return temp_dir, annotation_file

        except ImportError:
            raise ImportError("请安装CVAT SDK: pip install cvat-sdk")
        except Exception as e:
            # 清理临时目录
            shutil.rmtree(temp_dir, ignore_errors=True)
            raise e


def xml_to_dict(xml_path):
    """
    将XML标注文件解析为Python字典结构

    参数:
        xml_path (str): XML文件路径

    返回:
        dict: 包含标注信息的嵌套字典结构
    """
    with open(xml_path, 'r', encoding='utf-8') as xml_file:
        return json.loads(json.dumps(xmltodict.parse(xml_file.read())))


def get_kpt_box(kpt_info):
    """
    计算关键点集的最小外接矩形（扩展20像素边距）

    参数:
        kpt_info (dict): 包含关键点信息的字典

    返回:
        tuple: 扩展后的矩形坐标 (xmin, ymin, xmax, ymax)
    """
    xmin = ymin = float('inf')
    xmax = ymax = float('-inf')
    points = kpt_info.get('points', [])
    if isinstance(points, dict):
        points = [points]

    for point in points:
        if point.get('@outside') == '1':
            continue
        try:
            x, y = map(float, point['@points'].split(','))
            xmin = min(xmin, x)
            ymin = min(ymin, y)
            xmax = max(xmax, x)
            ymax = max(ymax, y)
        except (ValueError, KeyError):
            continue

    # 如果没有有效关键点，返回空矩形
    if xmin == float('inf'):
        return (0, 0, 0, 0)

    return (xmin - 20, ymin - 20, xmax + 20, ymax + 20)  # 扩展20像素边距


def get_iou(box1, box2):
    """
    计算两个矩形的交并比（IoU）

    参数:
        box1 (tuple): 第一个矩形坐标 (x1, y1, x2, y2)
        box2 (tuple): 第二个矩形坐标 (x1, y1, x2, y2)

    返回:
        float: 交并比值 [0, 1]
    """
    b1x1, b1y1, b1x2, b1y2 = box1
    b2x1, b2y1, b2x2, b2y2 = box2

    # 确保坐标有效性
    if b1x2 <= b1x1 or b1y2 <= b1y1 or b2x2 <= b2x1 or b2y2 <= b2y1:
        return 0.0

    area1 = (b1x2 - b1x1) * (b1y2 - b1y1)
    area2 = (b2x2 - b2x1) * (b2y2 - b2y1)

    x1 = max(b1x1, b2x1)
    y1 = max(b1y1, b2y1)
    x2 = min(b1x2, b2x2)
    y2 = min(b1y2, b2y2)

    if x1 >= x2 or y1 >= y2:
        return 0.0

    intersection = (y2 - y1) * (x2 - x1)
    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def get_box_skeleton_mapper(boxes, skeletons):
    """
    使用匈牙利算法基于IoU匹配检测框与骨架标注

    参数:
        boxes (list): 检测框标注列表
        skeletons (list): 骨架标注列表

    返回:
        dict: 匹配关系字典 {box_index: skeleton_index}
    """
    if not boxes or not skeletons:
        return {}

    iou_matrix = []
    for box in boxes:
        try:
            box_coords = (
                float(box['@xtl']), float(box['@ytl']),
                float(box['@xbr']), float(box['@ybr'])
            )
            row = []
            for skel in skeletons:
                skel_box = get_kpt_box(skel)
                iou = get_iou(box_coords, skel_box)
                row.append(iou)
            iou_matrix.append(row)
        except (ValueError, KeyError):
            # 如果坐标解析失败，添加全0行
            iou_matrix.append([0.0] * len(skeletons))

    if not iou_matrix:
        return {}

    # 使用匈牙利算法找到最佳匹配（最大化IoU）
    try:
        row_ind, col_ind = linear_sum_assignment(-np.array(iou_matrix))

        # 构建匹配字典（仅保留有效匹配）
        mapper = {}
        for r, c in zip(row_ind, col_ind):
            if r < len(iou_matrix) and c < len(iou_matrix[r]) and iou_matrix[r][c] > 0.1:  # IoU阈值
                mapper[r] = c

        return mapper
    except ValueError:
        return {}


def validate_skeleton_quality(skeleton, img_width, img_height, min_valid_points=3):
    """
    检查骨架标注质量
    
    参数:
        skeleton: 骨架标注数据
        img_width, img_height: 图像尺寸
        min_valid_points: 最小有效关键点数量（绝对阈值）
    
    返回:
        tuple: (是否合格, 有效点数, 总点数, 错误信息)
    """
    points = skeleton.get('points', [])
    if isinstance(points, dict):
        points = [points]
    
    total_points = len(points)
    valid_points = 0
    
    # 统计有效关键点（在图像内且坐标有效）
    for point in points:
        if point.get('@outside') == '0':  # 在图像内的点
            try:
                x, y = map(float, point['@points'].split(','))
                # 检查是否在图像范围内
                if 0 <= x <= img_width and 0 <= y <= img_height:
                    valid_points += 1
            except (ValueError, KeyError):
                continue
    
    # 判断是否合格（使用绝对阈值）
    if valid_points < min_valid_points:
        error_msg = f"有效关键点过少: {valid_points}/{total_points} (阈值={min_valid_points})"
        return False, valid_points, total_points, error_msg
    
    return True, valid_points, total_points, "质量合格"


def validate_annotations(xml_path, debug=False):
    """
    执行标注数据校验，返回详细的错误信息列表

    参数:
        xml_path (str): XML标注文件路径
        debug (bool): 是否输出调试信息

    返回:
        list: 错误信息列表，每个元素为元组 (图片ID, 图片名称, 错误类型)
    """
    try:
        cvat_data = xml_to_dict(xml_path)
    except Exception as e:
        if debug:
            print(f"❌ 解析XML文件失败: {e}")
        return [('unknown', 'unknown', f"XML解析错误: {str(e)}")]

    images = cvat_data['annotations']['image']
    # 确保images是列表
    if isinstance(images, dict):
        images = [images]

    error_list = []  # 存储格式: [(img_id, img_name, error_type), ...]

    for img_info in images:
        img_id = img_info.get('@id', 'unknown')
        img_name = img_info['@name'].split('/')[-1] if '@name' in img_info else 'unknown'

        # 直接从XML获取图像尺寸
        try:
            w = int(img_info.get('@width', 0))
            h = int(img_info.get('@height', 0))
            if w <= 0 or h <= 0:
                raise ValueError("无效的图像尺寸")
        except (ValueError, TypeError):
            error_list.append((img_id, img_name, "无法获取图像尺寸"))
            if debug:
                print(f"   🚨 无法获取图像尺寸: width={img_info.get('@width')}, height={img_info.get('@height')}")
            continue

        if debug:
            print(f"\n🔍 处理图片 {img_id}: {img_name} ({w}x{h})")

        # 标准化数据结构
        boxes = img_info.get('box', [])
        if isinstance(boxes, dict):
            boxes = [boxes]
        elif not isinstance(boxes, list):
            boxes = []

        skeletons = img_info.get('skeleton', [])
        if isinstance(skeletons, dict):
            skeletons = [skeletons]
        elif not isinstance(skeletons, list):
            skeletons = []

        if debug:
            print(f"   📊 检测框数量: {len(boxes)}")
            print(f"   📊 骨架标注数量: {len(skeletons)}")

        # ------------------------- 检查标注数量是否合理 -------------------------
        # 直接匹配所有box和skeleton，不按z_order分组
        if len(boxes) > 0 or len(skeletons) > 0:
            # 检查是否单方存在
            if (len(boxes) == 0 and len(skeletons) > 0):
                error_list.append((img_id, img_name, "存在骨架标注但没有对应的检测框"))
                if debug:
                    print(f"   🚨 存在骨架标注但没有对应的检测框")
            elif (len(boxes) > 0 and len(skeletons) == 0):
                error_list.append((img_id, img_name, "存在检测框但没有对应的骨架标注"))
                if debug:
                    print(f"   🚨 存在检测框但没有对应的骨架标注")
            elif len(boxes) != len(skeletons):
                # 修正：只有当检测框和骨架标注数量不相等时才报告数量不匹配
                error_list.append((img_id, img_name, "检测框与骨架标注数量不匹配"))
                if debug:
                    print(f"   🚨 检测框与骨架标注数量不匹配")
            else:
                # 双方都存在且数量相等时进行IoU匹配检查
                # 修正：不因为匹配失败而报告数量不匹配，因为数量上是相等的
                mapper = get_box_skeleton_mapper(boxes, skeletons)
                if debug:
                    print(f"   🔗 IoU匹配结果: {len(mapper)} 对匹配")
                
                # 如果匹配数不等于数量，可能是由于骨架质量差导致的，这会在质量检查中报告
                # 这里不报告数量不匹配，因为数量实际上是相等的

        # ------------------------- 关键点位置检查 -------------------------
        # 定义错误类型常量
        POSITION_ERROR = "关键点位置异常"
        COORD_ERROR = "坐标格式错误"

        # 检查所有匹配的box-skeleton对
        position_error = False
        coord_error = False

        # 获取所有有效的box-skeleton匹配
        if boxes and skeletons:
            mapper = get_box_skeleton_mapper(boxes, skeletons)

            for box_idx, skel_idx in mapper.items():
                if box_idx >= len(boxes) or skel_idx >= len(skeletons):
                    continue

                box = boxes[box_idx]
                skel = skeletons[skel_idx]

                # 解析检测框坐标
                try:
                    xtl = float(box['@xtl'])
                    ytl = float(box['@ytl'])
                    xbr = float(box['@xbr'])
                    ybr = float(box['@ybr'])

                    # 检查检测框坐标是否在图像范围内
                    if xtl < 0 or ytl < 0 or xbr > w or ybr > h or xtl >= xbr or ytl >= ybr:
                        coord_error = True
                        if debug:
                            print(f"   🚨 检测框坐标超出图像范围: ({xtl:.1f}, {ytl:.1f}, {xbr:.1f}, {ybr:.1f})")
                        break
                except (ValueError, KeyError):
                    coord_error = True
                    if debug:
                        print(f"   🚨 检测框坐标格式错误")
                    break

                # 检查所有关键点
                points = skel.get('points', [])
                if isinstance(points, dict):
                    points = [points]

                for point in points:
                    if point.get('@outside') == '1':
                        continue

                    try:
                        x, y = map(float, point['@points'].split(','))
                    except (ValueError, KeyError):
                        coord_error = True
                        if debug:
                            print(f"   🚨 关键点坐标格式错误")
                        break

                    # 检查位置有效性（相对于检测框和图像边界）
                    if not (xtl <= x <= xbr and ytl <= y <= ybr) or \
                            not (0 <= x <= w and 0 <= y <= h):
                        position_error = True
                        if debug:
                            print(f"   🚨 关键点位置异常: ({x:.2f}, {y:.2f}) 超出边界")
                        break

                if position_error or coord_error:
                    break

        if coord_error:
            error_list.append((img_id, img_name, COORD_ERROR))
        elif position_error:
            error_list.append((img_id, img_name, POSITION_ERROR))

        # ------------------------- 骨架标注质量检查 -------------------------
        # 检查所有骨架标注的有效关键点数量
        # 修正：质量检查是独立的，不影响其他检查结果
        for skel_idx, skeleton in enumerate(skeletons):
            is_valid, valid_count, total_count, quality_msg = validate_skeleton_quality(
                skeleton, w, h, 
                min_valid_points=3  # 使用绝对阈值3
            )
            
            if not is_valid:
                error_list.append((img_id, img_name, f"骨架{skel_idx}-{quality_msg}"))
                if debug:
                    print(f"   🚨 骨架标注质量警告: {quality_msg}")

    return sorted(error_list, key=lambda x: int(x[0]) if x[0].isdigit() else 0)


def validate_cvat_task(task_id, cvat_url, username, password, debug=False):
    """
    自动下载CVAT任务数据并执行校验

    参数:
        task_id (int): CVAT任务ID
        cvat_url (str): CVAT服务器URL
        username (str): CVAT用户名
        password (str): CVAT密码
        debug (bool): 是否输出调试信息

    返回:
        list: 错误信息列表
    """
    downloader = CVATDataDownloader(cvat_url, username, password)
    temp_dir = None

    try:
        print(f"🚀 开始下载CVAT任务 {task_id} 的数据...")
        temp_dir, xml_path = downloader.download_task_data(task_id)

        print(f"🔍 开始校验标注数据...")
        errors = validate_annotations(xml_path, debug=debug)
        
        return errors

    except Exception as e:
        print(f"❌ 处理CVAT任务时出错: {e}")
        return [('unknown', 'unknown', f"处理失败: {str(e)}")]
    
    finally:
        # 清理临时目录
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)
            if debug:
                print(f"🧹 已清理临时目录: {temp_dir}")


# 使用示例
if __name__ == '__main__':
    """
    主程序入口：自动下载CVAT数据并执行标注校验
    """
    # CVAT服务器配置
    CVAT_URL = "http://192.168.100.101:8080"  # 替换为实际的CVAT服务器URL
    USERNAME = "mengmeiye"  # 替换为CVAT用户名
    PASSWORD = "stmf@888"  # 替换为CVAT密码

    # 要校验的task ID
    TASK_ID = 3377  # 替换为实际的task ID

    # 执行校验（开启debug模式查看详细处理信息）
    errors = validate_cvat_task(
        task_id=TASK_ID,
        cvat_url=CVAT_URL,
        username=USERNAME,
        password=PASSWORD,
        debug=False
    )

    print("\n" + "=" * 60)
    print("标注问题报告：")
    print("-" * 60)
    print(f"{'图片ID':<10} | {'图片名称':<30} | {'错误类型'}")
    print("-" * 60)

    if not errors:
        print("✅ 未发现标注错误！")
    else:
        for img_id, img_name, error in errors:
            print(f"{img_id:<10} | {img_name:<30} | {error}")

    print(f"\n📊 总计发现 {len(errors)} 个错误")