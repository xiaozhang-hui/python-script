# video_person_detector_and_cropper-视频人物检测与裁剪器.py
"""
功能说明：
本脚本用于从视频中检测人物并裁剪保存：
1. 加载预训练的人物检测模型（ONNX格式）
2. 遍历指定目录中的所有视频文件
3. 对视频帧进行间隔采样（跳帧处理）
4. 使用模型检测视频帧中的人物
5. 根据置信度和尺寸过滤检测结果
6. 裁剪出符合条件的人物区域并保存
7. 生成带时间戳的唯一文件名保存裁剪结果
"""

import cv2
import os
import time
from onnx_infer.onnx_model_load import onnxinference
import datetime
import shutil
from tqdm import tqdm

def crop_person(res_dict, frame):
    """
    根据检测结果裁剪人物区域
    
    参数:
        res_dict: 检测结果字典，包含边界框坐标
        frame: 原始视频帧
        
    返回:
        裁剪后的人物区域图像
    """
    box = res_dict.get('box')
    return frame[box[1]:box[3], box[0]:box[2]]


def prcess_video(video_path, skip_frame):
    """
    处理视频文件，检测并返回人物类别（此函数在主程序中未使用）
    
    参数:
        video_path: 视频文件路径
        skip_frame: 跳帧间隔
        
    返回:
        检测到的人物类别集合
    """
    cap = cv2.VideoCapture(video_path)
    current_frame = 0
    result_list = set()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
            
        current_frame += 1
        if current_frame % skip_frame == 0:
            results = person_model.infer(frame)
            
            for res in results:
                if res == []:
                    continue
                    
                box = res.get('box')
                h = box[3] - box[1]
                w = box[2] - box[0]

                # 过滤不符合尺寸比例的检测框
                if w/h >= 0.5 or h < 80 or w < 40 or w/h < 0.3:
                    continue
                
                result_list.add(res.get('detect_class'))
                
            if len(result_list) > 0:
                return result_list
        else:
            break
            
    cap.release()
    return result_list
  

if __name__ == '__main__':
    ###############################
    # 人物检测模型配置
    person_model_infers = {
        'classification': 'det',  # 检测任务类型
        'model_path': '/mnt/code/trtiton_to_infer/models/PersonDet_YOLOv5m-7.0_960-b1-fp32_20230720-1.onnx',
        'input_size': 960,  # 模型输入尺寸
        'label_mapper': {0: 'person'}  # 类别标签映射
    }

    ###############################
    # 加载人物检测模型
    person_model = onnxinference(**person_model_infers)

    def video_to_crop_person(video_path, skip_count, store_dir):
        """
        处理视频文件，检测并裁剪保存人物区域
        
        参数:
            video_path: 视频文件路径
            skip_count: 跳帧间隔
            store_dir: 裁剪图片保存目录
            
        返回:
            处理状态（True/False）
        """
        if not os.path.exists(video_path):
            return False

        cap = cv2.VideoCapture(video_path)
        index = 0
        store_count = 0
        
        while True:
            index += 1
            ret, frame = cap.read()
            
            if ret:
                # 按指定间隔处理帧
                if index % skip_count == 0:
                    # 执行模型推理
                    infer_res = person_model.infer(frame)
                    
                    for res_dict in infer_res:
                        box = res_dict.get('box')
                        h = box[3] - box[1]
                        w = box[2] - box[0]

                        # 过滤低置信度检测结果
                        if res_dict.get('confidence') < 0.88:
                            continue

                        # 过滤小尺寸检测框
                        if h < 110 or w < 70:
                            continue
                
                        # 裁剪人物区域
                        person_crop = frame[box[1]:box[3], box[0]:box[2]]
                        
                        # 生成带时间戳的唯一文件名
                        rewrite_name = "labor" + "_" + str(datetime.datetime.now().strftime('%Y%m%d_%H%M%S%f')) + '.jpg'
                        
                        # 保存裁剪图片
                        cv2.imwrite(os.path.join(store_dir, rewrite_name), person_crop)
                        store_count += 1
            else:
                break
                
        video_name = video_path.split(os.sep)[-1]
        print('----------{}: 总共保存了{}张图片-----------'.format(video_name, store_count))
        cap.release()
        return True


    # 视频输入目录
    video_dir = '/mnt/datasets/tmp2/苍南核电数据/2026-4-14/看手机'
    # 裁剪图片保存目录
    store_dir = '/mnt/datasets/tmp2/苍南核电数据/2026-4-14/看手机/imgs'
    # 跳帧间隔（每25帧处理1帧）
    skip_count = 12
    
    # 创建目标目录（如果不存在）
    os.makedirs(store_dir, exist_ok=True)

    print('~~~~~~~~~~~|任务开始！|~~~~~~~~~~~~~')
    # 遍历处理所有视频文件
    for video in os.listdir(video_dir):
        print(f"正在处理{video}")
        video_path = os.path.join(video_dir, video)
        status = video_to_crop_person(video_path, skip_count, store_dir)
        if not status:
            print('{}! 处理失败！'.format(video))
    print('~~~~~~~~~~~~|任务结束！|~~~~~~~~~~~')
