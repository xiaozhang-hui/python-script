# person_detector_and_cropper-人物检测与裁剪器.py
"""
功能说明：
本脚本用于从输入图片中检测人物并裁剪保存：
1. 加载预训练的人物检测模型（ONNX格式）
2. 遍历输入图片目录中的所有图片
3. 对每张图片进行人物检测推理
4. 根据置信度和区域大小过滤检测结果
5. 裁剪出符合条件的人物区域并保存
6. 生成带时间戳的唯一文件名保存裁剪结果
"""

import cv2
import os
import datetime
from onnx_infer.onnx_model_load import onnxinference

def crop_person(res_dict, frame):
    """
    根据检测结果裁剪人物区域
    
    参数:
        res_dict: 检测结果字典，包含边界框坐标
        frame: 原始图像帧
        
    返回:
        裁剪后的人物区域图像
    """
    box = res_dict.get('box')
    return frame[box[1]:box[3], box[0]:box[2]]

def process_images(image_dir, store_dir):
    """
    处理图片文件夹中的所有图片，进行推理并保存裁剪后的人物区域
    
    参数:
        image_dir: 输入图片目录路径
        store_dir: 裁剪后图片保存目录路径
        
    返回:
        bool: 处理是否成功
    """
    # 检查输入目录是否存在
    if not os.path.exists(image_dir):
        print(f"错误：目录 {image_dir} 不存在！")
        return False

    # 获取目录中所有图像文件（支持jpg/jpeg/png格式）
    image_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
    image_files.sort()  # 按文件名排序处理

    store_count = 0  # 记录成功保存的图片数量

    # 遍历处理每张图片
    for image_file in image_files:
        image_path = os.path.join(image_dir, image_file)
        frame = cv2.imread(image_path)

        # 跳过无法读取的图片
        if frame is None:
            print(f"警告：无法读取图片 {image_file}，跳过处理")
            continue

        # 使用模型进行人物检测
        infer_res = person_model.infer(frame)

        # 处理每个检测结果
        for res_dict in infer_res:
            box = res_dict.get('box')
            h = box[3] - box[1]  # 计算边界框高度
            w = box[2] - box[0]  # 计算边界框宽度

            # 过滤条件：置信度低于0.88或区域太小（高度<110或宽度<70）
            if res_dict.get('confidence') < 0.88 or h < 110 or w < 70:
                continue

            # 裁剪人物区域
            person_crop = frame[box[1]:box[3], box[0]:box[2]]
            
            # 生成带时间戳的唯一文件名（格式：labor_年月日_时分秒微秒.jpg）
            rewrite_name = "labor_" + str(datetime.datetime.now().strftime('%Y%m%d_%H%M%S%f')) + '.jpg'
            save_path = os.path.join(store_dir, rewrite_name)
            
            # 保存裁剪后的人物图片
            cv2.imwrite(save_path, person_crop)
            store_count += 1

    print(f'-------- 图片处理完成：成功保存 {store_count} 张人物图片 --------')
    return True

if __name__ == '__main__':
    ###############################
    # 模型推理配置
    person_model_infers = {
        'classification': 'det',  # 检测任务类型
        'model_path': '/mnt/public/trtiton_to_infer/PersonDet_YOLOv5m-7.0_960-b1-fp32_20230720-1.onnx',
        'input_size': 960,  # 模型输入尺寸
        'label_mapper': {0: 'person'}  # 类别标签映射
    }

    ###############################
    # 加载人物检测模型
    person_model = onnxinference(**person_model_infers)

    # 设置输入和输出目录路径
    image_dir = '/mnt/'  # 输入图片目录
    store_dir = '/mnt/'  # 裁剪后图片保存目录

    # 创建输出目录（如果不存在）
    if not os.path.exists(store_dir):
        os.makedirs(store_dir)

    print('~~~~~~~~~~~|任务开始！|~~~~~~~~~~~~~')
    
    # 执行图片处理任务
    status = process_images(image_dir, store_dir)
    
    if not status:
        print('处理失败！')
    
    print('~~~~~~~~~~~~|任务结束！|~~~~~~~~~~~')
