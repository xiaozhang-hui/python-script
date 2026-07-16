# Video_Person_Detector-视频人物检测器.py
"""
视频人物检测与片段剪辑工具 - 优化版

功能说明：
1. 使用YOLOv5模型检测视频中的人物出现时间段
2. 合并相邻时间段并添加缓冲时间
3. 自动剪辑包含人物的片段并保存
4. 支持批量处理多个视频文件
5. 提供进度显示和统计信息

技术特点：
- 使用半精度浮点数加速推理
- 批处理提高处理效率
- 多线程视频剪辑
- 智能时间段合并算法
- 内存优化处理
- 代码结构优化，降低冗余
"""
import sys
import os
import subprocess
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from tqdm import tqdm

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

    from models.experimental import attempt_load
    from utils.augmentations import letterbox
    from utils.general import non_max_suppression

    YOLOv5_AVAILABLE = True
    print("✅ YOLOv5 可用")
except ImportError as e:
    print("⚠️ YOLOv5 不可用")
    YOLOv5_AVAILABLE = False


class Config:
    """配置参数管理类

    集中管理所有可配置参数，便于统一修改和维护
    所有参数都包含详细的注释说明
    """

    # 检测置信度阈值，大于此值的检测框才会被保留
    # 值范围：0.0-1.0，值越高要求检测越准确但可能漏检
    CONF_THRES = 0.25

    # 非极大值抑制的IOU阈值，用于去除重叠的检测框
    # 值范围：0.0-1.0，值越高允许的重叠度越大
    IOU_THRES = 0.45

    # YOLOv5模型权重文件路径
    # 需要预先训练好的模型文件，支持.pt格式
    WEIGHTS = "/mnt/code/trtiton_to_infer/models/PersonDet_YOLOv5m-7.0_640-b1-fp32_20250704-1.pt"

    # 批处理大小，每次推理处理的图像数量
    # 较大的批处理可以提高GPU利用率，但需要更多显存
    BATCH_SIZE = 16

    # 视频处理帧率，控制每秒处理的帧数
    # 值越低处理速度越快但检测精度可能降低
    PROCESS_FPS = 0.5

    # 是否使用半精度浮点数进行推理
    # True: 使用FP16，推理速度更快，显存占用更少
    # False: 使用FP32，精度更高但速度较慢
    USE_HALF_PRECISION = True

    # 剪辑片段前后增加的缓冲时间（秒）
    # 在检测到的人物时间段前后额外增加的时间，使剪辑更完整
    BUFFER_SECONDS = 10

    # 支持的视频文件格式列表
    # 程序会自动识别和处理这些格式的视频文件
    SUPPORTED_FORMATS = ['.mp4', '.avi', '.mov', '.mkv', '.flv', '.dav']

    # 模型输入图像尺寸
    # YOLOv5模型要求的输入图像大小，通常为640x640
    IMG_SIZE = 640

    # 时间段合并的最大间隔（秒）
    # 当两个检测到的时间段间隔小于此值时会被合并为一个时间段
    MAX_GAP = 10.0


class TimeUtils:
    """时间相关工具函数"""

    @staticmethod
    def format_time(seconds):
        """将秒数格式化为 HH:MM:SS 形式"""
        seconds = int(round(seconds))
        hours = seconds // 3600
        minutes = (seconds % 3600) // 60
        seconds = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    @staticmethod
    def time_to_seconds(time_str):
        """将时间字符串转换为秒数"""
        parts = list(map(int, time_str.split(':')))
        if len(parts) == 3:  # HH:MM:SS格式
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        elif len(parts) == 2:  # MM:SS格式
            return parts[0] * 60 + parts[1]
        else:
            raise ValueError("时间格式错误。请使用 'HH:MM:SS' 或 'MM:SS' 格式。")

    @staticmethod
    def get_video_duration(video_path):
        """使用FFmpeg获取视频时长（秒）"""
        try:
            cmd = [
                'ffprobe', '-v', 'error',
                '-show_entries', 'format=duration',
                '-of', 'csv=p=0', video_path
            ]
            result = subprocess.run(cmd, capture_output=True, text=True)
            if result.returncode == 0 and result.stdout.strip():
                return float(result.stdout.strip())
        except Exception as e:
            print(f"获取视频时长失败: {e}")
        return 0.0


class VideoCaptureWrapper:
    """视频捕获包装器"""

    def __init__(self, video_path):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        self.valid = self.cap.isOpened()

        if not self.valid:
            print(f"错误：无法打开视频文件 {video_path}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.cap:
            self.cap.release()

    def get_video_info(self):
        """获取视频信息"""
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        return fps, total_frames, duration

    def read_batch_frames(self, frame_indices, fps):
        """读取批处理帧"""
        batch_frames, batch_times = [], []

        for idx in frame_indices:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = self.cap.read()
            if ret:
                batch_frames.append(frame)
                batch_times.append(idx / fps)

        return batch_frames, batch_times


class BaseVideoProcessor:
    """视频处理基类"""

    def __init__(self, model, device, half):
        self.model = model
        self.device = device
        self.half = half
        self.img_size = Config.IMG_SIZE

    def preprocess_batch(self, frames):
        """批量预处理帧"""
        processed_images = []
        stride = max(int(self.model.stride.max()), 32)

        for frame in frames:
            img = letterbox(frame, self.img_size, stride=stride, auto=False)[0]
            img = img.transpose(2, 0, 1)  # HWC to CHW
            img = np.ascontiguousarray(img)
            processed_images.append(img)

        return np.stack(processed_images)

    def tensor_to_device(self, img_tensor):
        """张量设备转换和预处理"""
        img_tensor = img_tensor.to(self.device)
        if self.half:
            img_tensor = img_tensor.half()
        else:
            img_tensor = img_tensor.float()
        img_tensor /= 255.0  # 归一化
        return img_tensor

    def detect_batch(self, img_tensor):
        """批量检测"""
        with torch.no_grad():
            try:
                pred = self.model(img_tensor, augment=False, visualize=False)
                batch_results = []
                for p in pred:
                    detections = non_max_suppression(p, Config.CONF_THRES, Config.IOU_THRES)
                    batch_results.extend(detections)
                return batch_results
            except RuntimeError as e:
                if 'CUDA out of memory' in str(e):
                    torch.cuda.empty_cache()
                    print("\nCUDA内存不足，清空缓存后跳过本批")
                raise


class PersonDetector(BaseVideoProcessor):
    """人物检测器"""

    def __init__(self, model, device, half):
        super().__init__(model, device, half)
        self.reset_state()

    def reset_state(self):
        """重置检测状态"""
        self.person_detected = False
        self.interval_start = 0
        self.intervals = []

    def process_detection_results(self, batch_results, batch_times, duration, fps):
        """处理检测结果并更新时间段"""
        for j, detections in enumerate(batch_results):
            if j >= len(batch_times):
                continue

            current_time = batch_times[j]
            has_person = self._has_person(detections)
            self._update_intervals(has_person, current_time, duration)

    def _has_person(self, detections):
        """判断是否检测到人物"""
        if detections is None or len(detections) == 0:
            return False

        for *_, conf, cls in detections:
            if cls == 0 and conf > Config.CONF_THRES:
                return True
        return False

    def _update_intervals(self, has_person, current_time, duration):
        """更新时间段状态"""
        if has_person:
            if not self.person_detected:
                self.person_detected = True
                self.interval_start = max(0, current_time - 0.5)
        else:
            if self.person_detected:
                self.person_detected = False
                end_time = min(duration, current_time + 0.5)
                self.intervals.append((self.interval_start, end_time))

    def finalize_intervals(self, duration, total_frames, fps):
        """最终化时间段处理"""
        if self.person_detected:
            end_time = min(duration, (total_frames - 1) / fps + 0.5)
            self.intervals.append((self.interval_start, end_time))

        return self._process_intervals(duration)

    def _process_intervals(self, duration):
        # 合并原始时间段
        merged = merge_intervals(self.intervals, max_gap=Config.MAX_GAP)

        # 添加缓冲时间
        buffered = []
        for start, end in merged:
            buffered_start = max(0, start - Config.BUFFER_SECONDS)
            buffered_end = min(duration, end + Config.BUFFER_SECONDS)
            buffered.append((buffered_start, buffered_end))

        # 二次合并：合并添加缓冲后重叠或相接的区间
        final_intervals = merge_intervals(buffered, max_gap=0)

        return final_intervals


class VideoClipper:
    """视频剪辑器"""

    @staticmethod
    def clip_video_no_audio(input_path, output_path, start_time, end_time):
        """
        使用FFmpeg剪辑视频的指定时间段内容，并禁用音频

        参数:
            input_path: 输入视频文件的路径
            output_path: 输出剪辑后视频文件的路径
            start_time: 剪辑开始的时长（格式为 "HH:MM:SS" 或 "MM:SS"）
            end_time: 剪辑结束的时长（格式为 "HH:MM:SS" 或 "MM:SS"）
        """
        try:
            # 验证输入文件是否存在
            if not os.path.exists(input_path):
                raise FileNotFoundError(f"输入文件不存在: {input_path}")

            # 获取视频时长
            duration = TimeUtils.get_video_duration(input_path)

            # 转换时间格式
            start_sec = TimeUtils.time_to_seconds(start_time)
            end_sec = TimeUtils.time_to_seconds(end_time)

            # 验证时间范围
            if start_sec < 0:
                raise ValueError(f"开始时间不能为负数: {start_sec}秒")
            if end_sec > duration:
                raise ValueError(f"结束时间超出视频时长: {end_sec}秒 > {duration}秒")
            if start_sec >= end_sec:
                raise ValueError(f"开始时间必须小于结束时间: {start_sec}秒 >= {end_sec}秒")

            output_time = str(end_sec - start_sec)

            # 创建输出目录
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)

            # 构建FFmpeg命令
            cmd = [
                'ffmpeg',
                '-loglevel', 'error',  # 仅输出报错
                '-ss', start_time,  # 开始时间
                '-i', input_path,  # 输入文件
                '-to', output_time,  # 剪辑时长
                '-an',  # 禁用音频
                '-c:v', 'copy',  # 流复制（最快方式）
                '-y',  # 覆盖输出文件
                output_path
            ]

            # 执行命令
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                universal_newlines=True
            )

            # 实时读取stderr输出
            for line in process.stderr:
                print(line.strip())

            process.wait()  # 等待进程完成

            if process.returncode == 0:
                print(f"✓ 视频剪辑完成: {output_path}")

                # 获取输出文件信息
                if os.path.exists(output_path):
                    file_size = os.path.getsize(output_path) / (1024 * 1024)  # MB
                    print(f"输出文件大小: {file_size:.2f} MB")
                    return True
                else:
                    print("✗ 警告: 输出文件可能未正确生成")
                    return False
            else:
                print(f"✗ FFmpeg执行失败，返回码: {process.returncode}")
                return False

        except Exception as e:
            print(f"✗ 处理失败: {e}")
            # 如果出错，删除可能生成的不完整文件
            if os.path.exists(output_path):
                os.remove(output_path)
                print("已删除不完整的输出文件")
            return False


class ProcessingStats:
    """处理统计信息"""

    def __init__(self):
        self.total_videos = 0
        self.processed_videos = 0
        self.total_clips = 0
        self.total_duration = 0
        self.start_time = time.time()

    def update_video_count(self, count=1):
        """更新视频计数"""
        self.processed_videos += count

    def update_clip_count(self, count=1, duration=0):
        """更新剪辑计数"""
        self.total_clips += count
        self.total_duration += duration

    def get_elapsed_time(self):
        """获取已用时间"""
        return time.time() - self.start_time

    def print_summary(self):
        """打印统计摘要"""
        total_time = self.get_elapsed_time()
        print("\n" + "=" * 50)
        print("所有视频处理完成!")
        print(f"处理视频总数: {self.total_videos}")
        print(f"成功处理视频数: {self.processed_videos}")
        print(f"生成剪辑片段总数: {self.total_clips}")
        print(f"剪辑片段总时长: {TimeUtils.format_time(self.total_duration)}")
        print(f"总处理时间: {total_time:.1f}秒")


def merge_intervals(intervals, max_gap=10.0):
    """
    合并相邻的时间段

    参数：
        intervals: 时间段列表，每个元素为(start, end)元组
        max_gap: 允许的最大间隔时间（秒），超过此值不合并

    返回：
        list: 合并后的时间段列表
    """
    if not intervals:
        return []

    # 按开始时间排序
    intervals.sort(key=lambda x: x[0])

    merged = []
    start, end = intervals[0]

    for current_start, current_end in intervals[1:]:
        # 如果当前时间段与上一个时间段重叠或间隔小于max_gap秒，则合并
        if current_start <= end + max_gap:
            end = max(end, current_end)
        else:
            merged.append((start, end))
            start, end = current_start, current_end

    merged.append((start, end))
    return merged


def _print_detection_summary(total_frames, processed_frames, intervals, final_intervals):
    """打印检测结果摘要"""
    print("\n检测结果摘要:")
    print(f"总帧数: {total_frames}")
    print(f"处理帧数: {processed_frames} (每秒处理 {Config.PROCESS_FPS} 帧)")
    print(f"原始时间段数: {len(intervals)}")
    print(f"最终时间段数: {len(final_intervals)}")
    print(f"每个时间段前后各添加了{Config.BUFFER_SECONDS}秒缓冲")

    if not final_intervals:
        print("未检测到Person")
    else:
        print("\n最终时间段 (包含前后缓冲):")
        for i, (start, end) in enumerate(final_intervals, 1):
            start_sec, end_sec = int(round(start)), int(round(end))
            duration_sec = end_sec - start_sec
            print(
                f"{i}. {TimeUtils.format_time(start_sec)} - {TimeUtils.format_time(end_sec)} (时长: {duration_sec}秒)")


def detect_person_in_video(video_path, model, device, half):
    """检测视频中有人出现的时间段"""
    detector = PersonDetector(model, device, half)

    with VideoCaptureWrapper(video_path) as cap:
        if not cap.valid:
            return []

        fps, total_frames, duration = cap.get_video_info()
        frame_interval = max(1, int(fps // Config.PROCESS_FPS)) if fps > 0 else 1

        print(f"视频信息:")
        print(f" - 帧率: {fps:.2f} fps")
        print(f" - 总帧数: {total_frames}")
        print(f" - 时长: {TimeUtils.format_time(duration)}")
        print(f" - 处理策略: 每秒处理 {Config.PROCESS_FPS} 帧 (每 {frame_interval} 帧处理一次)")

        frame_indices = list(range(0, total_frames, frame_interval))
        pbar = tqdm(total=len(frame_indices), unit='帧', desc="检测进度")

        for i in range(0, len(frame_indices), Config.BATCH_SIZE):
            batch_indices = frame_indices[i:i + Config.BATCH_SIZE]
            batch_frames, batch_times = cap.read_batch_frames(batch_indices, fps)

            if not batch_frames:
                continue

            # 预处理和检测
            img_batch = detector.preprocess_batch(batch_frames)
            img_tensor = torch.from_numpy(img_batch)
            img_tensor = detector.tensor_to_device(img_tensor)

            batch_results = detector.detect_batch(img_tensor)
            detector.process_detection_results(batch_results, batch_times, duration, fps)

            pbar.update(len(batch_indices))

        pbar.close()

    final_intervals = detector.finalize_intervals(duration, total_frames, fps)
    _print_detection_summary(total_frames, len(frame_indices), detector.intervals, final_intervals)

    return final_intervals


def setup_device_and_model():
    """设置设备和加载模型"""
    device = 0 if torch.cuda.is_available() else "cpu"
    half = Config.USE_HALF_PRECISION and device != "cpu"

    print("\n" + "=" * 50)
    print("加载检测模型...")
    model = attempt_load(Config.WEIGHTS, device=device)

    if half:
        model.half()
        print("使用半精度浮点数(FP16)加速")
    else:
        model.float()
        print("使用单精度浮点数(FP32)")

    # 预热模型
    print("预热模型...")
    img = torch.zeros((1, 3, Config.IMG_SIZE, Config.IMG_SIZE), device=device)
    if half:
        img = img.half()
    _ = model(img) if device != 'cpu' else None

    return device, half, model


def find_video_files(input_folder):
    """查找所有支持的视频文件"""
    video_files = []
    for root, _, files in os.walk(input_folder):
        for file in files:
            if os.path.splitext(file)[1].lower() in Config.SUPPORTED_FORMATS:
                video_files.append(os.path.join(root, file))
    return video_files


def process_single_video(video_path, model, device, half, output_root, stats):
    """处理单个视频文件"""
    try:
        # 为当前视频创建输出子文件夹
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        output_dir = os.path.join(output_root, video_name)
        os.makedirs(output_dir, exist_ok=True)

        # 检测视频中有人出现的时间段
        intervals = detect_person_in_video(video_path, model, device, half)

        # 如果没有检测到人，跳过剪辑
        if not intervals:
            print(f"视频 {os.path.basename(video_path)} 中未检测到人，跳过剪辑。")
            return 0

        # 剪辑每个时间段
        clip_count = 0
        for i, (start_sec, end_sec) in enumerate(intervals, 1):
            # 格式化为字符串时间
            start_str = TimeUtils.format_time(start_sec)
            end_str = TimeUtils.format_time(end_sec)

            # 创建文件名友好的时间戳
            start_stamp = TimeUtils.format_time(start_sec).replace(':', '-')
            end_stamp = TimeUtils.format_time(end_sec).replace(':', '-')

            # 构建输出路径
            output_path = os.path.join(output_dir, f"片段{i}_{start_stamp}-{end_stamp}.mp4")

            # 剪辑视频
            print(f"剪辑片段 {i}/{len(intervals)}: {start_str} - {end_str}")
            if VideoClipper.clip_video_no_audio(video_path, output_path, start_str, end_str):
                clip_count += 1
                stats.update_clip_count(1, end_sec - start_sec)

        print(f"为视频 {os.path.basename(video_path)} 成功剪辑 {clip_count} 个片段")
        stats.update_video_count(1)
        return clip_count

    except Exception as e:
        print(f"处理视频 {video_path} 时出错: {str(e)}")
        return 0


def process_video_folder(input_folder, output_root):
    """处理文件夹中的所有视频文件"""
    # 设备设置和模型加载
    device, half, model = setup_device_and_model()

    # 查找视频文件
    video_files = find_video_files(input_folder)
    if not video_files:
        print(f"在文件夹 {input_folder} 中未找到支持的视频文件")
        return

    print(f"\n找到 {len(video_files)} 个视频文件:")
    for video in video_files:
        print(f" - {os.path.basename(video)}")

    # 创建输出目录
    os.makedirs(output_root, exist_ok=True)
    print(f"\n所有剪辑片段将保存到: {os.path.abspath(output_root)}")

    # 初始化统计信息
    stats = ProcessingStats()
    stats.total_videos = len(video_files)

    # 处理所有视频
    print("\n" + "=" * 50)
    print(f"开始处理 {stats.total_videos} 个视频...")

    for video_path in video_files:
        clip_count = process_single_video(video_path, model, device, half, output_root, stats)

        # 清理内存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 打印最终统计
    stats.print_summary()

    # 释放模型资源
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    # 设置输入文件夹路径
    input_folder = "/mnt/datasets/tmp/吉林石化/5-27历史视频/安全帽"  # 替换为您的视频文件夹路径
    output_root = "/mnt/datasets/tmp/吉林石化/5-27历史视频/安全帽/有人"  # 替换为您的保存路径

    # 开始处理
    process_video_folder(input_folder, output_root)