import cv2
import os
import datetime
import torch
from tqdm import tqdm
import sys

# 添加YOLOv5到Python路径
yolov5_path = "/mnt/code/yolov5"
if yolov5_path not in sys.path:
    sys.path.insert(0, yolov5_path)

print(f"Python路径包含: {sys.path}")
print(f"Torch版本: {torch.__version__}")
print(f"CUDA可用: {torch.cuda.is_available()}")

def process_video_simple(video_path, output_dir, skip_frames=25):
    """
    简化版的视频人物检测与裁剪
    """
    # 1. 尝试加载本地自定义模型
    custom_model_path = '/mnt/code/trtiton_to_infer/models/PersonDet_YOLOv5s-7.0_640-b1-fp32_20230717-2.pt'
    
    # 检查模型文件是否存在
    if not os.path.exists(custom_model_path):
        print(f"❌ 模型文件不存在: {custom_model_path}")
        return False
    
    print(f"✅ 模型文件存在，大小为: {os.path.getsize(custom_model_path) / 1024 / 1024:.2f} MB")
    
    try:
        # 方法一：使用torch.hub加载本地模型（最简单的方式）
        print("尝试使用torch.hub加载模型...")
        model = torch.hub.load('ultralytics/yolov5', 'custom', 
                               path=custom_model_path, 
                               force_reload=True,
                               device='0' if torch.cuda.is_available() else 'cpu')
        print(f"✅ 通过torch.hub加载模型成功")
        
    except Exception as e:
        print(f"❌ torch.hub加载失败: {e}")
        
        try:
            # 方法二：使用本地YOLOv5代码加载
            print("尝试使用本地YOLOv5代码加载模型...")
            
            # 导入必要的模块
            import models
            import utils
            
            # 使用attempt_load（最常用的方法）
            from models.experimental import attempt_load
            from utils.general import check_img_size, non_max_suppression
            
            # 加载模型
            device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
            model = attempt_load(custom_model_path, device=device)
            model.eval()  # 设置为评估模式
            
            print(f"✅ 通过attempt_load加载模型成功")
            
        except Exception as e2:
            print(f"❌ 所有方法都失败了: {e2}")
            import traceback
            traceback.print_exc()
            return False
    
    # 2. 配置模型参数
    model.conf = 0.88  # 置信度阈值
    model.iou = 0.45   # NMS IoU阈值
    
    # 3. 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 4. 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"❌ 无法打开视频文件: {video_path}")
        return False
    
    frame_count = 0
    saved_count = 0
    
    # 获取视频总帧数用于进度显示
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        print("⚠️ 无法获取视频总帧数，可能视频格式不支持")
        cap.release()
        return False
    
    print(f"视频总帧数: {total_frames}")
    
    # 5. 处理视频帧
    try:
        with tqdm(total=total_frames, desc=f"处理 {os.path.basename(video_path)}", unit='帧') as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                pbar.update(1)
                
                # 跳帧处理
                if frame_count % skip_frames != 0:
                    continue
                
                # 推理 - 需要转换为RGB格式
                # YOLOv5期望的输入是RGB格式，但OpenCV读取的是BGR
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # 进行推理
                if hasattr(model, 'predict'):  # 对于torch.hub加载的模型
                    results = model(img_rgb)
                    # 获取检测结果
                    detections = results.xyxy[0]  # [x1, y1, x2, y2, confidence, class]
                else:  # 对于attempt_load加载的模型
                    # 需要手动进行预处理
                    from utils.general import letterbox
                    
                    # 调整图像大小
                    img0 = img_rgb.copy()
                    img = letterbox(img0, 640, stride=32)[0]
                    img = img.transpose(2, 0, 1)  # HWC to CHW
                    img = torch.from_numpy(img).to(model.device)
                    img = img.float() / 255.0  # 0-255 to 0.0-1.0
                    if img.ndimension() == 3:
                        img = img.unsqueeze(0)
                    
                    # 推理
                    with torch.no_grad():
                        pred = model(img)[0]
                    
                    # NMS
                    from utils.general import non_max_suppression
                    pred = non_max_suppression(pred, 0.88, 0.45)
                    detections = pred[0] if len(pred[0]) > 0 else torch.empty((0, 6))
                
                # 处理检测结果
                for detection in detections:
                    if len(detection) == 6:  # [x1, y1, x2, y2, confidence, class]
                        x1, y1, x2, y2, conf, cls = detection
                        # 确保检测到的是person类 (cls == 0)
                        if int(cls) == 0:  # person类
                            x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
                            
                            # 计算边界框尺寸
                            h = y2 - y1
                            w = x2 - x1
                            
                            # 过滤小尺寸
                            if h >= 110 and w >= 70:
                                # 确保坐标在图像范围内
                                h_img, w_img = frame.shape[:2]
                                x1 = max(0, min(x1, w_img - 1))
                                y1 = max(0, min(y1, h_img - 1))
                                x2 = max(0, min(x2, w_img - 1))
                                y2 = max(0, min(y2, h_img - 1))
                                
                                # 裁剪人物
                                person_crop = frame[y1:y2, x1:x2]
                                
                                # 检查裁剪区域是否有效
                                if person_crop.size > 0:
                                    # 生成文件名
                                    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S%f')
                                    video_name = os.path.splitext(os.path.basename(video_path))[0]
                                    filename = f"{video_name}_person_{timestamp}_{saved_count:06d}.jpg"
                                    
                                    # 保存
                                    cv2.imwrite(os.path.join(output_dir, filename), person_crop)
                                    saved_count += 1
    
    except Exception as e:
        print(f"❌ 处理视频时发生错误: {e}")
        import traceback
        traceback.print_exc()
        return False
    finally:
        cap.release()
    
    print(f"✅ 保存了 {saved_count} 张图片")
    return True


if __name__ == '__main__':
    # 示例使用
    video_dir = '/mnt/caohui/1'
    store_dir = '/mnt/caohui/2'
    skip_count = 25
    
    # 创建目标目录（如果不存在）
    os.makedirs(store_dir, exist_ok=True)

    print('~~~~~~~~~~~|任务开始！|~~~~~~~~~~~~~')
    print(f"视频目录: {video_dir}")
    print(f"输出目录: {store_dir}")
    print(f"跳帧间隔: {skip_count}")
    
    # 统计处理结果
    total_videos = 0
    success_videos = 0
    failed_videos = []
    
    # 遍历处理所有视频文件
    for video in os.listdir(video_dir):
        video_path = os.path.join(video_dir, video)
        
        # 检查是否为视频文件
        if os.path.isfile(video_path) and video.lower().endswith(('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv')):
            total_videos += 1
            print(f"\n正在处理 {video} ({total_videos}/{len(os.listdir(video_dir))})")
            
            status = process_video_simple(video_path, store_dir, skip_count)
            
            if status:
                success_videos += 1
            else:
                failed_videos.append(video)
                print(f'{video} 处理失败！')
    
    print('\n' + '='*50)
    print('任务完成统计:')
    print(f'总视频数: {total_videos}')
    print(f'成功处理: {success_videos}')
    print(f'失败处理: {len(failed_videos)}')
    
    if failed_videos:
        print('失败视频列表:')
        for v in failed_videos:
            print(f'  - {v}')
    
    print('~~~~~~~~~~~~|任务结束！|~~~~~~~~~~~')