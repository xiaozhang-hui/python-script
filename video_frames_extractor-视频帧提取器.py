# videoframesextractorffmpegtimebased-视频帧提取器.py
"""
功能说明：
使用FFmpeg实现的时间间隔视频帧提取器，按指定时间间隔提取帧图像。

主要特点：
1. 支持小数时间间隔（如0.5秒），实现每秒多帧提取
2. 使用FFmpeg直接提取，高效稳定
3. 支持多种视频格式
4. 多进程并行处理
5. 详细的进度和错误处理

参数说明：
- video_root: 视频文件所在目录
- output_dir: 截图保存目录
- timeinterval: 时间间隔（秒，支持小数如0.5）
"""

import os
import subprocess
from tqdm import tqdm
import re
import multiprocessing
from functools import partial

def diagnose_ffmpeg_error(video_path, output_dir, time_interval, stderr_output):
    """诊断FFmpeg错误原因"""
    error_lower = stderr_output.lower()
    
    # 添加视频路径到错误信息
    video_info = f" (视频: {os.path.basename(video_path)})"
    
    if "no such file or directory" in error_lower:
        return f"文件不存在或路径错误{video_info}"
    
    elif "permission denied" in error_lower:
        return f"文件权限不足，无法读取视频或写入输出目录{video_info}"
    
    elif "invalid data found" in error_lower or "format not found" in error_lower:
        return f"视频文件损坏或格式不支持{video_info}"
    
    elif "operation not permitted" in error_lower:
        return f"操作被系统拒绝，可能是权限问题{video_info}"
    
    elif "out of memory" in error_lower:
        return f"内存不足，尝试减少并发进程数{video_info}"
    
    elif "disk full" in error_lower:
        return f"磁盘空间不足{video_info}"
    
    elif "filter not found" in error_lower:
        return f"FFmpeg过滤器错误，时间间隔参数可能无效: {time_interval}{video_info}"
    
    elif "invalid argument" in error_lower:
        return f"参数无效，检查视频路径和输出目录{video_info}"
    
    elif "connection timed out" in error_lower:
        return f"网络超时（如果是网络视频）{video_info}"
    
    elif "bitstream not supported" in error_lower:
        return f"不支持的视频编码格式{video_info}"
    
    else:
        return f"未知FFmpeg错误: {stderr_output[:200]}...{video_info}"

def get_video_duration(video_path):
    """使用FFmpeg获取视频时长（秒）"""
    try:
        cmd = [
            'ffprobe',
            '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'csv=p=0',
            video_path
        ]

        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode == 0:
            duration_str = result.stdout.strip()
            if duration_str:
                return float(duration_str)
    except Exception as e:
        print(f"获取视频时长失败: {e}")
    return 0.0


def extract_frames(video_path, output_dir, time_interval, prefix):
    """使用FFmpeg按时间间隔提取帧"""
    try:
        filename = os.path.basename(video_path)
        base_name = os.path.splitext(filename)[0]

        # 清理文件名中的特殊字符，确保可以作为文件名前缀
        safe_base_name = re.sub(r'[\\/*?:"<>|]', '_', base_name)

        # 构建输出文件名模式（包含视频名称前缀）
        output_pattern = os.path.join(output_dir, f"{prefix}_{safe_base_name}_frame%06d.png")

        # 获取视频时长
        duration = get_video_duration(video_path)
        if duration <= 0:
            error_msg = f"无法获取视频时长或视频无效: {video_path}"
            return False, 0, error_msg  # 修复：返回三个值

        # 构建FFmpeg命令
        cmd = [
            'ffmpeg',
            '-i', video_path,
            '-vf', f'fps=1.0/{time_interval}',  # 按时间间隔（每秒1/time_interval帧）
            '-f', 'image2',
            '-threads', '8',
            '-y',  # 覆盖输出文件
            '-hide_banner',  # 隐藏banner信息
            '-loglevel', 'error',  # 只显示错误信息
            '-codec', 'png',
            output_pattern
        ]

        # 运行FFmpeg命令
        result = subprocess.run(cmd, capture_output=True, text=True)

        if result.returncode != 0:
            error_diagnosis = diagnose_ffmpeg_error(
                video_path, output_dir, time_interval, result.stderr
            )
            return False, 0, error_diagnosis

        # 计算实际提取的帧数
        frames_extracted = int(duration / time_interval) + 1
        return True, frames_extracted, "成功"
    except Exception as e:
        error_msg = f"处理视频时出错: {e}"
        return False, 0, error_msg
        
def check_environment():
    """检查运行环境"""
    # 检查FFmpeg是否可用
    try:
        subprocess.run(['ffmpeg', '-version'], capture_output=True, check=True)
        subprocess.run(['ffprobe', '-version'], capture_output=True, check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False, "FFmpeg或FFprobe未安装或不可用"
    
    return True, "环境检查通过"

def check_video_file(video_path):
    """检查视频文件是否可读"""
    if not os.path.exists(video_path):
        return False, "文件不存在"
    if not os.access(video_path, os.R_OK):
        return False, "文件不可读"
    return True, "文件可访问"

def process_video(args):
    """处理单个视频文件的包装函数"""
    video_path, output_dir, time_interval, prefix = args
    success, frames, error_msg = extract_frames(video_path, output_dir, time_interval, prefix)
    return success, frames, error_msg


def main():
    # 配置参数
    video_root = r"/mnt/tmpdatasets/wenzhichuan/cn_260403/2026-04-01/2BSA-21.8M-4103房间-枪机01_20260401165802"
    output_dir = r"/mnt/tmpdatasets/belt1"
    time_interval = 0.2
    prefix = "belt1"

    # 环境检查
    env_ok, env_msg = check_environment()
    if not env_ok:
        print(f"环境检查失败: {env_msg}")
        return

    # 验证参数
    if time_interval <= 0.1:
        print("错误: 时间间隔必须大于0.1秒")
        return

    if not os.path.exists(video_root):
        print(f"视频目录不存在: {video_root}")
        return

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有视频文件
    video_extensions = ('.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv')
    videofiles = []
    for root, _, files in os.walk(video_root):
        for file in files:
            if file.lower().endswith(video_extensions):
                videofiles.append(os.path.join(root, file))

    if not videofiles:
        print("未找到视频文件")
        return

    print(f"找到 {len(videofiles)} 个视频文件")

    # 计算进程数
    process_count = min(multiprocessing.cpu_count(), len(videofiles), 8)
    print(f"使用 {process_count} 个进程并行处理")

    # 准备参数
    args = [(video_path, output_dir, time_interval, prefix) for video_path in videofiles]

    # 使用多进程处理
    successful_files = 0
    total_frames = 0
    failed_files = []

    with multiprocessing.Pool(processes=process_count) as pool:
        with tqdm(total=len(videofiles), desc="处理进度") as pbar:
            for result in pool.imap_unordered(process_video, args):
                success, frames, error_msg = result
                if success:
                    successful_files += 1
                    total_frames += frames
                else:
                    failed_files.append(error_msg)
                    # 立即显示错误信息
                    tqdm.write(f"错误: {error_msg}")
                pbar.update(1)
                pbar.set_postfix({
                    "成功": successful_files,
                    "帧数": total_frames,
                    "失败": len(failed_files)
                })

    # 统计结果
    print("\n处理完成！")
    print(f"成功处理文件: {successful_files}/{len(videofiles)}")
    print(f"总提取帧数: {total_frames}")
    
    # 显示失败统计
    if failed_files:
        print(f"\n失败文件统计 ({len(failed_files)} 个):")
        for i, error in enumerate(failed_files[:10]):  # 只显示前10个错误
            print(f"  {i+1}. {error}")
        if len(failed_files) > 10:
            print(f"  ... 还有 {len(failed_files) - 10} 个错误")

    # 统计所有生成的图片文件
    all_images = 0
    for root, _, files in os.walk(output_dir):
        for file in files:
            if file.lower().endswith('.png'):
                all_images += 1

    print(f"总图片文件数: {all_images}")
    
if __name__ == "__main__":
    main()
