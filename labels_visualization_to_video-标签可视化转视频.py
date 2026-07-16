# label_visualization_to_video-标签可视化转视频.py
"""
功能说明：
本脚本用于将目标检测标签文件（YOLO格式）可视化并生成视频：
1. 读取指定目录下的图像文件（PNG格式）和对应的标签文件（TXT格式）
2. 根据标签信息在图像上绘制目标边界框
3. 将所有处理后的图像合成为视频文件
4. 支持不同类别目标使用不同颜色标注（当前实现中类别0和1均使用绿色）
"""

import os
import cv2
from PIL import Image, ImageDraw, ImageFont
import numpy as np


def draw_label_box(image, label_str_list):
    """
    在图像上绘制目标边界框
    
    参数:
        image: OpenCV格式的输入图像（BGR格式）
        label_str_list: 目标标签列表，每个元素为(class_idx, cx, cy, w, h)元组
        
    返回:
        绘制了边界框的OpenCV格式图像（BGR格式）
    """
    # 将OpenCV图像转换为PIL图像以便绘制
    image_pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image_pil)
    
    # 获取图像尺寸
    h, w, _ = image.shape

    # 遍历所有目标标签
    for label in label_str_list:
        # 解析标签信息：类别索引、中心点坐标比例、宽高比例
        class_idx, center_x_ratio, center_y_ratio, w_ratio, h_ratio = map(float, label)
        
        # 计算边界框实际尺寸
        box_w = int(w_ratio * w)
        box_h = int(h_ratio * h)
        
        # 计算边界框左上角坐标
        x1 = int(center_x_ratio * w - 0.5 * box_w)
        y1 = int(center_y_ratio * h - 0.5 * box_h)
        x2 = x1 + box_w
        y2 = y1 + box_h

        # 根据类别设置不同颜色（当前实现中类别0和1均为绿色）
        if class_idx == float(0):
            draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 255, 0), width=2)
        if class_idx == float(1):
            draw.rectangle([(x1, y1), (x2, y2)], outline=(0, 255, 0), width=2)
        
    # 将PIL图像转换回OpenCV格式
    return cv2.cvtColor(np.array(image_pil), cv2.COLOR_RGB2BGR)


if __name__ == '__main__':
    """
    主程序入口：执行标签可视化并生成视频
    """
    # 设置标签文件所在目录
    label_dir = '/mnt/caohui/txt-labels'

    # 视频参数设置
    frame_width = 1920   # 视频宽度（像素）
    frame_height = 1080  # 视频高度（像素）
    frame_rate = 30      # 视频帧率（FPS）
    
    # 初始化视频写入器（使用MJPG编码器）
    out = cv2.VideoWriter(
        os.path.join(label_dir, 'output_video.mp4'), 
        cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'), 
        frame_rate, 
        (frame_width, frame_height)
    )

    # 遍历目录中的所有文件
    for filename in sorted(os.listdir(label_dir)):
        # 只处理PNG图像文件
        if not filename.endswith('.PNG'):
            continue

        # 构建图像文件路径
        img_path = os.path.join(label_dir, filename)
        print(f'处理图像: {filename}')

        # 获取文件名前缀（不含扩展名）
        prefix_name = filename.split('.')[0]
        print(f'文件前缀: {prefix_name}')

        # 构建对应的标签文件名
        label_name = f'{prefix_name}.txt'
        print(f'标签文件: {label_name}')

        # 构建标签文件路径
        label_path = os.path.join(label_dir, label_name)

        # 读取标签文件内容
        label_str_list = []
        with open(label_path, 'r') as file:
            for line in file:
                # 去除首尾空白字符并分割
                line_str = line.strip()
                line_str_list = line_str.split(' ')
                print(f'标签行: {line_str_list}')
                # 将标签信息添加到列表中
                label_str_list.append(tuple(line_str_list))

        print(f'完整标签列表: {label_str_list}')

        # 读取原始图像
        image = cv2.imread(img_path)
        
        # 在图像上绘制边界框
        image = draw_label_box(image, label_str_list)

        # 将处理后的图像写入视频
        out.write(image)

    # 释放视频写入器资源
    out.release()
    print("视频生成完成！")
