import os

def check_yolo_annotations(folder_path):
    """
    检查指定文件夹下所有TXT文件中的标注行数是否为两行。
    如果不是，记录文件名称并统计数量。
    """
    invalid_files = []  # 存储不符合条件的文件名

    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        if filename.endswith('.txt'):
            file_path = os.path.join(folder_path, filename)
            
            # 读取TXT文件内容
            with open(file_path, 'r', encoding='utf-8') as file:
                lines = file.readlines()
            
            # 过滤空行并计算有效行数
            non_empty_lines = [line.strip() for line in lines if line.strip()]
            
            # 检查行数是否为2
            if len(non_empty_lines) != 2:
                invalid_files.append(filename)

    # 输出结果
    print(f"标注框数量不是两个的文件共有 {len(invalid_files)} 个：")
    for filename in invalid_files:
        print(filename)

if __name__ == "__main__":
    folder_path = "/mnt/tmpdatasets/JL_smoke_head_01-finish1_20250918/labels"
    if os.path.isdir(folder_path):
        check_yolo_annotations(folder_path)
    else:
        print("输入的路径无效，请重新运行程序并提供有效路径。")