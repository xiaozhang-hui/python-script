# ClassLabelReplacer.py - 类别标签替换器.py
import os

def replace_class_label(directory):
    """
    批量替换目录中所有txt文件内的类别标签编号
    
    功能说明：
    1. 递归遍历指定目录及其子目录中的所有文件
    2. 筛选出所有.txt格式的标签文件
    3. 读取每个标签文件的每一行内容
    4. 仅处理类别编号为1的行，将其替换为0
    5. 保持其他类别编号的行不变
    6. 将修改后的内容写回原文件（仅当内容有变化时）
    7. 输出被修改的文件路径
    
    参数：
    directory: 需要处理的根目录路径
    
    注意事项：
    - 仅处理YOLO格式的标签文件（每行第一个数字为类别编号）
    - 只将类别1替换为0，其他类别保持不变
    - 文件编码使用UTF-8
    """
    # 遍历目录中的所有文件（包括子目录）
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.txt'):  # 只处理txt格式的标签文件
                file_path = os.path.join(root, file)
                
                # 读取文件内容
                with open(file_path, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                
                # 处理每一行内容
                updated_lines = []
                for line in lines:
                    parts = line.strip().split()
                    if len(parts) > 0 and parts[0] == '0':  # 检查是否为类别1
                        parts[0] = '1'  # 替换为类别0
                        updated_line = ' '.join(parts) + '\n'
                    else:
                        updated_line = line  # 保持原样
                    updated_lines.append(updated_line)
                
                # 仅当内容有变化时才写回文件
                if lines != updated_lines:
                    with open(file_path, 'w', encoding='utf-8') as f:
                        f.writelines(updated_lines)
                    print(f"已更新文件: {file_path}")

if __name__ == '__main__':
    # 设置目标文件夹路径
    directory_path = '/mnt/caohui/1'
    
    # 调用函数执行替换操作
    replace_class_label(directory_path)
