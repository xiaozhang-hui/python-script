# image_composition_tool-图像合成工具.py
"""
功能说明：
本脚本用于自动合成带标注的训练数据集：
1. 从多个文件夹读取背景图片和贴图图片（支持透明通道）
2. 对贴图进行随机旋转和缩放处理
3. 在背景图片上智能放置多张贴图（避免重叠）
4. 自动生成YOLO格式的标注文件
5. 在合成图片上绘制边界框并保存结果
6. 支持批量生成指定数量的合成图片
"""

import cv2
import numpy as np
import os
import random
import time

# 图片文件夹的贴图路径
img_dir_paste_A = r'/mnt/datasets/tmp/连云港防异物工具/贴图/工具抠图/百分表'  # A类贴图图片路径
img_dir_paste_B = r'/mnt/datasets/tmp/连云港防异物工具/贴图/所有工具抠图'  # B类贴图图片路径
img_dir_bg = r'/mnt/datasets/tmp/连云港防异物工具/贴图/大背景'  # 背景图片路径
img_dir_output = r'/mnt/chenhongming/20250108'  # 图片保存路径

# 如果输出文件夹不存在，则创建它
if not os.path.exists(img_dir_output):
    os.makedirs(img_dir_output)

# 设置参数生成图片的数量
num_images_to_generate = 10

# 贴图图片列表
paste_images_A = [img for img in os.listdir(img_dir_paste_A) if img.lower().endswith('.png')]
paste_images_B = [img for img in os.listdir(img_dir_paste_B) if img.lower().endswith('.png')]
background_images = [img for img in os.listdir(img_dir_bg) if img.lower().endswith(('.png', '.jpg', '.jpeg'))]

def random_rotate_image(image_path):
    """
    随机旋转图片
    参数：
        image_path: 图片文件路径
    返回：
        rotated_image: 旋转后的图片（保留alpha通道）
    """
    # 读取图片，保留alpha通道
    image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)

    # 获取图片尺寸
    (h, w) = image.shape[:2]

    # 随机旋转角度（0-360度）
    angle = np.random.uniform(0, 360)

    # 计算旋转矩阵
    M = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)

    # 计算旋转后的图片尺寸
    cos = np.abs(M[0, 0])
    sin = np.abs(M[0, 1])

    nW = int((h * sin) + (w * cos))
    nH = int((h * cos) + (w * sin))

    # 调整旋转中心
    M[0, 2] += (nW/2) - w/2
    M[1, 2] += (nH/2) - h/2

    # 应用旋转
    rotated_image = cv2.warpAffine(image, M, (nW, nH))

    return rotated_image

def resize_to_quarter_of_background(paste_img, bg_width, bg_height):
    """
    调整贴图尺寸（不超过背景的1/4）
    参数：
        paste_img: 贴图图片
        bg_width: 背景宽度
        bg_height: 背景高度
    返回：
        resized_img: 调整后的贴图
    """
    paste_height, paste_width = paste_img.shape[:2]

    # 计算背景的四分之一尺寸
    quarter_bg_width = bg_width / 4
    quarter_bg_height = bg_height / 4

    if paste_width > quarter_bg_width or paste_height > quarter_bg_height:
        # 如果贴图大于背景的四分之一，不进行缩放
        resized_img = paste_img
        new_width, new_height = paste_width, paste_height
    else:
        # 如果贴图小于或等于背景的四分之一，就放大到背景的四分之一
        scale_factor = max(quarter_bg_width / paste_width, quarter_bg_height / paste_height)
        new_width = int(paste_width * scale_factor)
        new_height = int(paste_height * scale_factor)
        resized_img = cv2.resize(paste_img, (new_width, new_height))

    print(f"调整后的贴图宽{new_width}，贴图高{new_height}")
    return resized_img

def can_place_new_image(existing_images, bg_width, bg_height, new_width, new_height, try_count=100):
    """
    检查是否可以在背景上放置新贴图（避免重叠）
    参数：
        existing_images: 已放置的贴图列表
        bg_width: 背景宽度
        bg_height: 背景高度
        new_width: 新贴图宽度
        new_height: 新贴图高度
        try_count: 最大尝试次数
    返回：
        can_place: 是否可以放置
        position: 放置位置(x,y)或None
    """
    if new_width > bg_width or new_height > bg_height:
        return False, (None, None)

    max_x = bg_width - new_width
    max_y = bg_height - new_height

    for _ in range(try_count):  # 限制最大尝试次数，避免无限循环
        x = random.randint(0, max_x)
        y = random.randint(0, max_y)
        new_image = {'x': x, 'y': y, 'w': new_width, 'h': new_height}

        # 检查新图是否与现有图重叠
        for existing_image in existing_images:
            if (new_image['x'] + new_image['w'] <= existing_image['x'] or
                    new_image['x'] >= existing_image['x'] + existing_image['w'] or
                    new_image['y'] + new_image['h'] <= existing_image['y'] or
                    new_image['y'] >= existing_image['y'] + existing_image['h']):
                continue
            else:
                break
        else:  # 如果没有与已有贴图重叠的情况
            return True, (x, y)

    return False, (None, None)  # 无法找到合适的位置

def save_yolo_labels_and_draw_rects(rects, bg_img, bg_width, bg_height, output_txt_path, paste_x, paste_y):
    """
    保存YOLO标签并在图片上绘制矩形框
    参数：
        rects: 物体边界框列表(x,y,w,h)
        bg_img: 背景图片
        bg_width: 背景宽度
        bg_height: 背景高度
        output_txt_path: 标签文件保存路径
        paste_x: 贴图在背景上的x坐标
        paste_y: 贴图在背景上的y坐标
    """
    with open(output_txt_path, 'w') as f:
        for rect in rects:
            x, y, w, h = rect  # 获取物体在贴图中的局部坐标

            # 将局部坐标转为背景图片上的全局坐标
            global_x = x + paste_x
            global_y = y + paste_y

            # 计算YOLO格式的中心点坐标和宽高相对值
            x_center = (global_x + w / 2) / bg_width
            y_center = (global_y + h / 2) / bg_height
            width = w / bg_width
            height = h / bg_height

            # 写入YOLO格式：类ID设为0
            f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")

            # 在背景图片上绘制矩形框（绿色）
            cv2.rectangle(bg_img, (global_x, global_y), (global_x + w, global_y + h), (0, 255, 0), 2)

def find_all_bounding_rects(paste_img):
    """
    使用alpha通道找到所有物体的边界矩形
    参数：
        paste_img: 贴图图片（带alpha通道）
    返回：
        bounding_rects: 边界矩形列表(x,y,w,h)
    """
    # 提取alpha通道
    alpha_channel = paste_img[:, :, 3]

    # 将alpha通道二值化
    _, binary = cv2.threshold(alpha_channel, 1, 255, cv2.THRESH_BINARY)

    # 检测图像中的所有轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # 对每个轮廓找到边界矩形（轴对齐的矩形）
    bounding_rects = []
    for contour in contours:
        if cv2.contourArea(contour) > 0:
            bounding_rect = cv2.boundingRect(contour)
            bounding_rects.append(bounding_rect)

    return bounding_rects

def paste_image(paste_img_paths, bg_img_path, output_img_path):
    """
    将多张贴图粘贴到背景图片上
    参数：
        paste_img_paths: 贴图路径列表
        bg_img_path: 背景图片路径
        output_img_path: 输出图片路径
    返回：
        success: 是否成功合成图片
    """
    # 读取背景图片
    bg_img = cv2.imread(bg_img_path)

    # 获取背景的尺寸
    bg_height, bg_width = bg_img.shape[:2]

    existing_images = []

    for paste_img_path in paste_img_paths:
        # 读取贴图图片
        paste_img = random_rotate_image(paste_img_path)

        # 确保贴图尺寸符合要求
        paste_img = resize_to_quarter_of_background(paste_img, bg_width, bg_height)
        paste_height, paste_width = paste_img.shape[:2]

        # 如果贴图大于背景图片的尺寸，跳过该贴图
        if paste_width > bg_width or paste_height > bg_height:
            print("贴图尺寸大于背景图片尺寸，跳过该贴图。")
            continue

        # 查找合适的位置
        can_place, (x, y) = can_place_new_image(existing_images, bg_width, bg_height, paste_width, paste_height)
        if not can_place:
            print("无法找到合适的位置，跳过该贴图。")
            continue

        # 将贴图信息添加到已存在的贴图列表中
        existing_images.append({'x': x, 'y': y, 'w': paste_width, 'h': paste_height})

        # 查找贴图中的所有物体边界框
        bounding_rects = find_all_bounding_rects(paste_img)
        if bounding_rects is not None:
            # 保存YOLO格式标签，生成与图片相同的文件名但扩展名为.txt
            output_txt_path = output_img_path.replace('.jpg', '.txt')

            # 保存YOLO标签并在图片上绘制矩形框
            save_yolo_labels_and_draw_rects(bounding_rects, bg_img, bg_width, bg_height, output_txt_path, x, y)

        # 创建掩码，掩码是贴图的alpha通道
        mask = paste_img[:, :, 3] / 255.0

        # 将贴图图片贴到背景图片上，考虑透明度
        for c in range(0, 3):  # 对于RGB三个颜色通道
            bg_img[y:y + paste_height, x:x + paste_width, c] = (1 - mask) * bg_img[y:y + paste_height, x:x + paste_width, c] + mask * paste_img[:, :, c]

    # 如果贴图数量不符合要求，不保存图片
    if len(existing_images) > 0:
        # 保存合成的图片
        cv2.imwrite(output_img_path, bg_img)
        return True
    else:
        return False

# 确保输出文件夹存在
if not os.path.exists(img_dir_output):
    os.makedirs(img_dir_output)

generated_count = 0

# 生成图片
while generated_count < num_images_to_generate:
    # 随机选择背景图片
    bg_img_path = os.path.join(img_dir_bg, random.choice(background_images))
    bg_is_read = cv2.imread(bg_img_path)
    if bg_is_read is None:
        continue

    # 从A文件夹中随机选择一张贴图图片
    paste_img_path_A = os.path.join(img_dir_paste_A, random.choice(paste_images_A))

    # 从B文件夹中随机选择三张贴图图片
    paste_img_paths_B = random.sample([os.path.join(img_dir_paste_B, img) for img in paste_images_B], 2)

    # 合并贴图路径（A类1张 + B类2张）
    paste_img_paths = [paste_img_path_A] + paste_img_paths_B

    # 生成输出图片的路径，使用贴图的文件名并添加时间戳
    paste_img_name = os.path.basename(paste_img_path_A).split('.')[0]  # 获取贴图文件名（不带扩展名）
    timestamp = int(time.time() * 1000)
    output_img_path = os.path.join(img_dir_output, f'{paste_img_name}_{timestamp}.jpg')

    # 执行贴图操作
    if paste_image(paste_img_paths, bg_img_path, output_img_path):
        generated_count += 1
        print(f'已生成图片 {generated_count}/{num_images_to_generate}')
    else:
        print(f'跳过图片，没有有效的贴图')
