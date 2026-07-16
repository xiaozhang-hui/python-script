# video_clipper_without_audio-视频无音频剪辑器.py
"""
功能说明：
改进版：使用ffprobe获取视频时长，更准确高效
"""

import os
import subprocess
import re
from datetime import datetime

def time_to_seconds(time_str):
    """将时间字符串转换为秒数"""
    parts = list(map(int, time_str.split(':')))
    if len(parts) == 3:  # HH:MM:SS格式
        return parts[0]*3600 + parts[1]*60 + parts[2]
    elif len(parts) == 2:  # MM:SS格式
        return parts[0]*60 + parts[1]
    else:
        raise ValueError("时间格式错误。请使用 'HH:MM:SS' 或 'MM:SS' 格式。")

def get_video_duration(input_path):
    """使用ffprobe获取视频时长（秒数）"""
    try:
        # 使用ffprobe直接获取时长（秒）
        cmd = [
            'ffprobe', 
            '-i', input_path, 
            '-show_entries', 'format=duration', 
            '-v', 'quiet', 
            '-of', 'csv=p=0'
        ]
        
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        
        if result.returncode == 0:
            duration_str = result.stdout.strip()
            if duration_str:
                duration = float(duration_str)
                return duration
            else:
                raise ValueError("ffprobe返回空结果")
        else:
            print("ffprobe获取时长失败")
            
    except Exception as e:
        print(f"ffprobe获取时长失败: {e}")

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
        
        # 获取视频时长（使用改进的ffprobe方法）
        duration = get_video_duration(input_path)
        
        # 转换时间格式
        start_sec = time_to_seconds(start_time)
        end_sec = time_to_seconds(end_time)
        
        # 验证时间范围
        if start_sec < 0:
            raise ValueError(f"开始时间不能为负数: {start_sec}秒")
        if end_sec > duration:
            raise ValueError(f"结束时间超出视频时长: {end_sec}秒 > {duration}秒")
        if start_sec >= end_sec:
            raise ValueError(f"开始时间必须小于结束时间: {start_sec}秒 >= {end_sec}秒")
        output_time = str(end_sec-start_sec)
        # 创建输出目录
        output_dir = os.path.dirname(output_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        else:
            print(f"输出目录未创建/确认: {output_dir}")
    
        # 构建FFmpeg命令
        cmd = [
            'ffmpeg',
            '-loglevel', 'error',      #仅输出报错
            '-ss', start_time,      # 开始时间
            '-i', input_path,       # 输入文件
            '-to', output_time,        # 剪辑时长
            '-an',                  # 禁用音频
            '-c:v', 'copy',         # 流复制（最快方式）
            '-y',                   # 覆盖输出文件
            output_path
        ]
        
        # 执行命令并显示进度
        process = subprocess.Popen(
            cmd, 
            stdout=subprocess.PIPE, 
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,  # 行缓冲
            universal_newlines=True
        )
        
        # 实时读取stderr输出（包含进度信息）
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

# 使用示例
if __name__ == "__main__":
    input_video = '/mnt/caohui/output_.mp4'
    output_video = '/mnt/caohui/output16.mp4'
    start_time = "02:45"
    end_time = "04:09"
    
    print("开始视频剪辑...")
    success = clip_video_no_audio(input_video, output_video, start_time, end_time)