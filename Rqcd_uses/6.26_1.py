import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import os
import glob
import time
import threading
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple
import csv
from datetime import datetime
import logging
from logging.handlers import TimedRotatingFileHandler

# 配置日志 - 添加UTF-8编码支持和按日轮换
# 创建logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)

# 创建按日轮换的文件处理器
file_handler = TimedRotatingFileHandler(
    filename='rqdc.log',
    # filename='/home/pi/rqsp.log'  # 日志文件路径
    when='midnight',  # 每天午夜轮换
    interval=1,       # 间隔1天
    backupCount=30,   # 保留30天的日志文件
    encoding='utf-8',
    delay=False
)

# 设置日志格式
formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)

# 添加处理器到logger
logger.addHandler(file_handler)


# 图片输入配置 - 2个文件夹结构
BACKGROUND_FOLDER = "background_images"     # 背景建模图片文件夹（5张图片）
DETECTION_FOLDER = "detection_image" # 检测图片文件夹（1张图片）
ROI_CSV_FILE = "roi_coordinates.csv"        # ROI坐标CSV文件
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']  # 支持的图片格式
BACKGROUND_MODELING_IMAGES = 5              # 用于背景建模的图片数量
BACKGROUND_CHECK_INTERVAL = 30  # 文件监控配置-背景图片检查间隔（秒） - 半分钟
DETECTION_CHECK_INTERVAL = 1   #  文件监控配置-检测图片检查间隔（秒） - 一分钟
ROI_CHECK_INTERVAL = 30        # 文件监控配置-ROI坐标文件检查间隔（秒） - 半分钟

# 降分辨率配置
RESOLUTION_SCALE = 0.5  # 降分辨率倍数，0.5表示降为原图的1/2

# 全局变量用于文件监控
background_last_modified = None # 背景图片最后修改时间
detection_last_modified = None # 检测图片最后修改时间
roi_last_modified = None  # ROI坐标文件最后修改时间
image_num_last_modified = None  # image_num.txt文件最后修改时间
current_image_num = None  # 当前处理的图片编号
monitoring_active = False # 文件监控是否激活
monitor_thread = None # 文件监控线程
backSub_global = None  # 全局背景减除器
roi_regions_global = []  # 全局ROI区域

# 记录三个ROI区域的异物总面积
roi1_area = 0
roi2_area = 0
roi3_area = 0

# 保存最新的结果图片
latest_result_image = None

# 用于跟踪当前日期
current_date = None

def roi_time(roi1_area, roi2_area, roi3_area):
    """
    记录ROI区域异物入侵面积到roi_time.csv文件中，按时间段分类
    
    参数:
    roi1_area: ROI1区域内检测到的异物入侵总面积（像素）
    roi2_area: ROI2区域内检测到的异物入侵总面积（像素） 
    roi3_area: ROI3区域内检测到的异物入侵总面积（像素）
    """
    global current_date
    
    csv_filename = "roi_time.csv"
    now = datetime.now()
    today = now.date()
    current_hour = now.hour
    
    # 根据当前小时确定时间段ID
    if 23 <= current_hour or current_hour < 1:
        time_id = 0  # 23点到1点
    elif 1 <= current_hour < 3:
        time_id = 2  # 1点到3点
    elif 3 <= current_hour < 5:
        time_id = 4  # 3点到5点
    elif 5 <= current_hour < 7:
        time_id = 6  # 5点到7点
    elif 7 <= current_hour < 9:
        time_id = 8  # 7点到9点
    elif 9 <= current_hour < 11:
        time_id = 10  # 9点到11点
    elif 11 <= current_hour < 13:
        time_id = 12  # 11点到13点
    elif 13 <= current_hour < 15:
        time_id = 14  # 13点到15点
    elif 15 <= current_hour < 17:
        time_id = 16  # 15点到17点
    elif 17 <= current_hour < 19:
        time_id = 18  # 17点到19点
    elif 19 <= current_hour < 21:
        time_id = 20  # 19点到21点
    else:  # 21 <= current_hour < 23
        time_id = 22  # 21点到23点
    
    # 检查是否需要重置文件（新的一天或首次运行）
    if current_date != today or not os.path.exists(csv_filename):
        current_date = today
        # 创建或重置文件（仅在新的一天或首次运行时）
        initialize_roi_time_csv(csv_filename)
    
    # 读取现有数据
    data = {}
    if os.path.exists(csv_filename):
        try:
            with open(csv_filename, 'r', newline='', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    data[int(row['TIME_ID'])] = {
                    'ROI1': int(row['ROI1']),
                    'ROI2': int(row['ROI2']),
                    'ROI3': int(row['ROI3'])
                }
        except Exception as e:
            print(f"读取roi_time.csv文件时出错: {e}")
            initialize_roi_time_csv(csv_filename)
            return
    
    # 更新当前时间段的数据
    data[time_id] = {
        'ROI1': int(roi1_area),
        'ROI2': int(roi2_area),
        'ROI3': int(roi3_area)
    }
    
    # 确保24时段的值等于0时段的值
    if time_id == 0:
        data[24] = data[0].copy()
    elif 24 in data and 0 in data:
        data[24] = data[0].copy()
    
    # 写入更新后的数据
    try:
        with open(csv_filename, 'w', newline='', encoding='utf-8') as file:
            fieldnames = ['TIME_ID', 'ROI1', 'ROI2', 'ROI3']
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            
            # 按时间ID顺序写入
            time_ids = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
            for tid in time_ids:
                if tid in data:
                    writer.writerow({
                        'TIME_ID': tid,
                        'ROI1': data[tid]['ROI1'],
                        'ROI2': data[tid]['ROI2'],
                        'ROI3': data[tid]['ROI3']
                    })
                else:
                    writer.writerow({
                        'TIME_ID': tid,
                        'ROI1': 0,
                        'ROI2': 0,
                        'ROI3': 0
                    })
        
        logging.info(f"ROI时间段数据已更新到 {csv_filename} - 时间段{time_id}: ROI1={roi1_area}px, ROI2={roi2_area}px, ROI3={roi3_area}px")
        
    except Exception as e:
        logging.error(f"保存roi_time.csv文件时出错: {e}")

def initialize_roi_time_csv(csv_filename):
    """
    初始化roi_time.csv文件，所有面积值设为0
    仅在程序首次运行或新的一天开始时调用
    """
    try:
        with open(csv_filename, 'w', newline='', encoding='utf-8') as file:
            fieldnames = ['TIME_ID', 'ROI1', 'ROI2', 'ROI3']
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            
            # 写入所有时间段，初始面积为0
            time_ids = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
            for time_id in time_ids:
                writer.writerow({
                    'TIME_ID': time_id,
                    'ROI1': 0,
                    'ROI2': 0,
                    'ROI3': 0
                })
        
        logging.info(f"已初始化 {csv_filename} 文件")
        
    except Exception as e:
        logging.error(f"初始化roi_time.csv文件时出错: {e}")





# def save_roi_areas_to_csv(roi1_area, roi2_area, roi3_area, csv_filename="roi_detection_results.csv"):
#     """
#     将ROI区域的入侵面积保存到CSV文件中
#     每次检测都会覆盖文件，只保留最新的数据
    
#     Args:
#         roi1_area: ROI1区域的入侵面积
#         roi2_area: ROI2区域的入侵面积  
#         roi3_area: ROI3区域的入侵面积
#         csv_filename: CSV文件名
#     """
#     try:
#         # 准备数据行
#         data_row = {
#             'ROI1面积(px)': int(roi1_area),
#             'ROI2面积(px)': int(roi2_area), 
#             'ROI3面积(px)': int(roi3_area)
#         }
        
#         # 每次都重新创建文件，覆盖之前的内容
#         with open(csv_filename, 'w', newline='', encoding='utf-8-sig') as csvfile:
#             fieldnames = ['ROI1面积(px)', 'ROI2面积(px)', 'ROI3面积(px)']
#             writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
#             # 写入表头
#             writer.writeheader()
            
#             # 写入最新的数据行
#             writer.writerow(data_row)
            
#         logging.info(f"最新ROI面积数据已保存到 {csv_filename}")
        
#     except Exception as e:
#         logging.error(f"保存CSV文件时出错: {e}")

def get_image_files(folder_path, silent=False):
    """获取文件夹中的所有图片文件，按文件名排序--X函数返回一个包含完整文件路径的字符串列表"""
    if not os.path.exists(folder_path):
        if not silent:
            logging.error(f"错误：图片文件夹 '{folder_path}' 不存在")
        return []
    
    image_files = []
    for ext in IMAGE_EXTENSIONS:
        pattern = os.path.join(folder_path, f"*{ext}")
        image_files.extend(glob.glob(pattern))
        # 也搜索大写扩展名
        pattern = os.path.join(folder_path, f"*{ext.upper()}")
        image_files.extend(glob.glob(pattern))
    
    # 去除重复的文件路径（不同大小写扩展名可能指向同一文件）
    image_files = list(set(image_files))
    
    # 按文件名排序，确保图片按时间戳顺序读取
    image_files.sort()
    
    if not image_files:
        if not silent:
            logging.error(f"错误：在文件夹 '{folder_path}' 中没有找到支持的图片文件")
            logging.error(f"支持的格式：{IMAGE_EXTENSIONS}")
        return []
    else:
        if not silent:
            logging.info(f"在文件夹 '{folder_path}' 中找到 {len(image_files)} 张图片")
            if image_files:
                logging.info(f"第一张图片: {os.path.basename(image_files[0])}")
                if len(image_files) > 1:
                    logging.info(f"最后一张图片: {os.path.basename(image_files[-1])}")
    
    return image_files

# def get_single_image(folder_path, expected_count=1, silent=False):
#     """获取文件夹中的单张图片--X图片数量 = expected_count则返回第一张图片路径：if图片数量 ≠ expected_count-第一张图片路径-警告信息 + 使用首图的声明"""
#     image_files = get_image_files(folder_path, silent=silent)
#     if len(image_files) == 0:
#         return None
#     elif len(image_files) != expected_count:
#         if not silent:
#             logging.warning(f"警告：文件夹 '{folder_path}' 中有 {len(image_files)} 张图片，期望 {expected_count} 张")
#             logging.warning(f"将使用第一张图片: {os.path.basename(image_files[0])}")
    
#     return image_files[0]

def load_roi_from_csv(csv_file_path):
    """
    从CSV文件加载ROI坐标，并自动缩放以适配降分辨率后的图片
    CSV格式要求：
    ROI_ID,X,Y
    1,100,150
    1,200,150
    1,200,250
    1,100,250
    2,300,100
    2,400,100
    ...
    
    注意：CSV文件中的坐标是基于原图尺寸的，加载时会自动除以RESOLUTION_SCALE
    """
    try:
        if not os.path.exists(csv_file_path):
            logging.error(f"错误：ROI坐标文件 '{csv_file_path}' 不存在")
            return []
        
        df = pd.read_csv(csv_file_path)
        
        # 检查必要的列
        required_columns = ['ROI_ID', 'X', 'Y']
        if not all(col in df.columns for col in required_columns):
            logging.error(f"错误：CSV文件缺少必要的列。需要：{required_columns}")
            logging.error(f"实际列：{list(df.columns)}")
            return []
        
        roi_regions = []
        
        # 按ROI_ID分组
        for roi_id in sorted(df['ROI_ID'].unique()):
            roi_data = df[df['ROI_ID'] == roi_id]
            # 将坐标除以RESOLUTION_SCALE以适配降分辨率后的图片
            points = [(int(row['X'] / RESOLUTION_SCALE), int(row['Y'] / RESOLUTION_SCALE)) for _, row in roi_data.iterrows()]
            
            if len(points) >= 3:  # 至少需要3个点形成多边形
                roi_regions.append(points)
                logging.info(f"加载ROI区域 {roi_id}：{len(points)} 个坐标点 (已缩放 {RESOLUTION_SCALE}倍)")
                # 显示缩放前后的坐标示例
                if len(points) > 0:
                    orig_x = int(df[df['ROI_ID'] == roi_id]['X'].iloc[0])
                    orig_y = int(df[df['ROI_ID'] == roi_id]['Y'].iloc[0])
                    scaled_x, scaled_y = points[0]
                    logging.info(f"  坐标示例: 原图({orig_x}, {orig_y}) -> 缩放后({scaled_x}, {scaled_y})")
            else:
                logging.warning(f"警告：ROI区域 {roi_id} 只有 {len(points)} 个点，需要至少3个点")
        
        logging.info(f"成功从CSV文件加载 {len(roi_regions)} 个ROI区域 (坐标已缩放 {RESOLUTION_SCALE}倍)")
        return roi_regions
        
    except Exception as e:
        logging.error(f"读取ROI坐标文件失败: {e}")
        return []

def validate_folder_structure():
    """验证2个文件夹的结构是否正确"""
    logging.info("=== 验证文件夹结构 ===")
    
    # 验证背景建模文件夹
    background_files = get_image_files(BACKGROUND_FOLDER)
    if len(background_files) == 0:
        logging.error(f"错误：背景建模文件夹 '{BACKGROUND_FOLDER}' 中没有图片")
        return False, None, None, None
    elif len(background_files) < BACKGROUND_MODELING_IMAGES:
        logging.warning(f"警告：背景建模文件夹中只有 {len(background_files)} 张图片，期望 {BACKGROUND_MODELING_IMAGES} 张")
        logging.warning("将使用所有可用图片进行背景建模")
    
    # 验证检测文件夹
    # detection_image = get_single_image(DETECTION_FOLDER, 1)
    # 这块是修改后的
    detection_image_path = os.path.join(DETECTION_FOLDER, "detection_image.jpg")
    if os.path.exists(detection_image_path):
        detection_image = detection_image_path
    else:
        detection_image = None
    # 这块是修改后的
    if detection_image is None:
        logging.error(f"错误：检测文件夹 '{DETECTION_FOLDER}' 中没有图片")
        return False, None, None, None
    
    # 验证并加载ROI坐标
    roi_regions = load_roi_from_csv(ROI_CSV_FILE)
    if not roi_regions:
        logging.warning(f"警告：无法从 '{ROI_CSV_FILE}' 加载ROI坐标，将使用全局检测模式")
        roi_regions = []  # 确保为空列表，而不是None
    
    logging.info("文件夹结构验证成功！")
    return True, background_files, detection_image, roi_regions

def build_background_model(backSub, image_files, num_images=5):
    """
    使用前几张图片建立背景模型
    
    Args:
        backSub: MOG2背景减除器
        image_files: 图片文件列表
        num_images: 用于建模的图片数量
    """
    logging.info(f"\n=== 开始背景建模：使用前 {num_images} 张图片 ===")
    
    if len(image_files) < num_images:
        logging.warning(f"警告：图片数量不足，仅有 {len(image_files)} 张图片")
        num_images = len(image_files)
    
    for i in range(num_images):
        frame = cv2.imread(image_files[i])
        if frame is None:
            logging.warning(f"警告：无法读取图片 {image_files[i]}")
            continue
        
        # 应用背景减除器进行学习，学习率设为1.0进行快速学习
        _ = backSub.apply(frame, learningRate=0.25)
        
    logging.info(f"背景建模进度: {i+1}/{num_images} - {os.path.basename(image_files[i])}")
    
    logging.info("=== 背景建模完成 ===\n")
    # 添加保存背景模型图像的代码
    try:
        background_image = backSub.getBackgroundImage()
        if background_image is not None:
            # 创建保存目录
            save_dir = "background_model_results"
            if not os.path.exists(save_dir):
                os.makedirs(save_dir)
            
            # 覆盖模式：使用固定文件名
            save_path = f"{save_dir}/background_model.jpg"
            cv2.imwrite(save_path, background_image)
            logging.info(f"背景模型图像已保存到: {save_path}")
    except Exception as e:
        logging.error(f"保存背景模型图像失败: {e}")

def get_file_modified_time(file_path):
    """获取文件的最新修改时间"""
    try:
        if os.path.exists(file_path):
            return os.path.getmtime(file_path)
        else:
            return None
    except Exception as e:
        logging.error(f"获取文件修改时间失败: {e}")
        return None

def get_first_image_in_folder(folder_path, silent=False):
    """获取文件夹中的第一张图片路径"""
    image_files = get_image_files(folder_path, silent=silent)
    if image_files:
        return image_files[0]
    return None

def read_image_num_from_file():
    """从image_num.txt文件中读取图片编号"""
    image_num_file = os.path.join(DETECTION_FOLDER, "image_num.txt")
    try:
        if os.path.exists(image_num_file):
            with open(image_num_file, 'r', encoding='utf-8') as f:
                content = f.read().strip()
                if content.isdigit():
                    return int(content)
                else:
                    logging.warning(f"image_num.txt文件内容不是有效数字: {content}")
                    return None
        else:
            logging.warning(f"image_num.txt文件不存在: {image_num_file}")
            return None
    except Exception as e:
        logging.error(f"读取image_num.txt文件失败: {e}")
        return None

def write_image_num_low_file(image_num):
    """生成image_num_low.txt文件并写入图片编号"""
    image_num_low_file = os.path.join(DETECTION_FOLDER, "image_num_low.txt")
    try:
        with open(image_num_low_file, 'w', encoding='utf-8') as f:
            f.write(str(image_num))
        logging.info(f"已生成image_num_low.txt文件，写入编号: {image_num}")
        return True
    except Exception as e:
        logging.error(f"生成image_num_low.txt文件失败: {e}")
        return False

# 精度配置结构体 - 方便编译前调整参数
@dataclass
class DetectionPrecisionConfig:
    """检测精度配置类"""
    # 四个区域的最小轮廓面积阈值（从上到下）
    min_contour_areas: List[int]
    # 四个区域的形态学操作核大小
    morph_kernel_sizes: List[Tuple[int, int]]
    # 四个区域的阈值参数
    threshold_values: List[int]
    # 四个区域的名称
    region_names: List[str]
    # 四个区域的颜色（BGR格式）
    region_colors: List[Tuple[int, int, int]]
    
    def __post_init__(self):
        """验证配置参数"""
        assert len(self.min_contour_areas) == 4, "必须配置4个区域的轮廓面积阈值"
        assert len(self.morph_kernel_sizes) == 4, "必须配置4个区域的形态学核大小"
        assert len(self.threshold_values) == 4, "必须配置4个区域的阈值参数"
        assert len(self.region_names) == 4, "必须配置4个区域的名称"
        assert len(self.region_colors) == 4, "必须配置4个区域的颜色"

# 修改后的精度配置
DEFAULT_PRECISION_CONFIG = DetectionPrecisionConfig(
    # 从上到下精度递减（面积阈值递增）
    min_contour_areas=[100, 160, 170, 180],  # 降低所有区域的面积阈值
    
    # 从上到下精度递减（核大小递增）
    morph_kernel_sizes=[(3, 3), (3, 3), (4, 4), (4, 4)],  # 上部保留更多细节
    
    # 从上到下精度递减（阈值递增）
    threshold_values=[190, 191, 192, 193],  # 上部对变化更敏感
    
    # 区域名称
    region_names=["Zone-1(Max)", "Zone-2(High)", "Zone-3(Med)", "Zone-4(Low)"],
    
    # 区域颜色保持不变（为了视觉一致性）
    region_colors=[(255, 0, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255)]
)

# ROI区域配置
max_roi_count = 3  # 最大ROI区域数量



def update_background_model(backSub):
    """更新背景建模"""
    logging.info(f"\n=== 检测到背景图片变化，开始更新背景建模 ===")
    
    # 获取最新的背景图片列表（静默模式，避免重复日志）
    background_files = get_image_files(BACKGROUND_FOLDER, silent=True)
    if not background_files:
        logging.error("错误：背景图片文件夹为空，无法更新背景建模")
        return False
    
    # 重新创建背景减除器（真正实现重置）
    global backSub_global
    backSub_global = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=200, detectShadows=False)
    backSub_global.setBackgroundRatio(0.8)
    backSub_global.setNMixtures(3)
    
    # 使用新的图片重新建立背景模型
    build_background_model(backSub_global, background_files, len(background_files))
    
    logging.info("=== 背景建模更新完成 ===\n")
    return True

def perform_detection_with_current_model_and_num(backSub, roi_regions, detection_image_path, image_num):
    """使用当前背景模型执行检测操作，支持指定检测图片和编号"""
    logging.info(f"\n=== 开始执行图片{image_num}的检测 ===")
    
    # 读取指定的检测图片
    frame = cv2.imread(detection_image_path)
    if frame is None:
        logging.error(f"错误：无法读取检测图片 {detection_image_path}")
        return False
    
    current_image_name = os.path.basename(detection_image_path)
    logging.info(f"开始检测图片: {current_image_name}")
    
    # 创建用于显示的彩色图像副本
    display_frame = frame.copy()
    
    # 绘制ROI区域
    draw_roi_polygons(display_frame, roi_regions, [])
    
    # 异物入侵检测 - 只在ROI区域内进行，使用分区精度
    valid_detections = []
    # 存储通过校验的异常区域（轮廓+分区+面积）
    zone_stats = {i: {'count': 0, 'total_area': 0} for i in range(4)}
    # 按4个垂直分区统计异常数量和总面积
    if len(roi_regions) > 0:
        # 创建ROI掩码
        roi_mask = get_combined_roi_mask(frame.shape, roi_regions)
        
        # 1. 获取前景掩码（直接使用彩色图像），学习率设为较小值保持背景稳定
        fgMask = backSub.apply(frame, learningRate=0.01)
        
        # 2. 将前景掩码与ROI掩码进行与运算，只保留ROI区域内的检测结果
        fgMask = cv2.bitwise_and(fgMask, roi_mask)
        
        # 3. 分区域处理 - 使用不同精度配置
        processed_mask = np.zeros_like(fgMask)
        
        for zone in range(4):
            # 创建当前区域的掩码
            zone_height = frame.shape[0] // 4
            y_start = zone * zone_height
            y_end = (zone + 1) * zone_height if zone < 3 else frame.shape[0]
            
            zone_mask = np.zeros_like(fgMask)
            zone_mask[y_start:y_end, :] = 255
            
            # 获取当前区域的前景
            zone_fg = cv2.bitwise_and(fgMask, zone_mask)
            
            # 使用当前区域的精度配置处理
            config = DEFAULT_PRECISION_CONFIG
            
            # 阈值处理
            _, zone_fg = cv2.threshold(zone_fg, config.threshold_values[zone], 255, cv2.THRESH_BINARY)
            
            # 形态学操作
            kernel_size = config.morph_kernel_sizes[zone]
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
            zone_fg = cv2.morphologyEx(zone_fg, cv2.MORPH_OPEN, kernel)
            
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                                    (kernel_size[0] + 2, kernel_size[1] + 2))
            zone_fg = cv2.morphologyEx(zone_fg, cv2.MORPH_CLOSE, kernel_close)
            
            # 合并到总掩码
            processed_mask = cv2.bitwise_or(processed_mask, zone_fg)
        
        # 4. 寻找轮廓（变化区域）
        contours, _ = cv2.findContours(processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fgMask = processed_mask  # 更新显示用的掩码
    else:
        logging.warning("警告：没有设置ROI区域，使用全局检测")
        # 如果没有选择ROI，使用全局检测（原有逻辑）
        fgMask = backSub.apply(frame, learningRate=0.01)
        _, fgMask = cv2.threshold(fgMask, 200, 255, cv2.THRESH_BINARY)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)
        
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_CLOSE, kernel_close)
        
        contours, _ = cv2.findContours(fgMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 使用精度配置处理检测结果
    for contour in contours:
        if len(roi_regions) > 0:
            # 使用分区精度处理
            is_valid, zone, area = process_contour_with_precision(contour, frame.shape[0], DEFAULT_PRECISION_CONFIG)
            if is_valid:
                valid_detections.append((contour, zone, area))
                zone_stats[zone]['count'] += 1
                zone_stats[zone]['total_area'] += area
        else:
            # 全局检测使用原有逻辑
            area = cv2.contourArea(contour)
            MIN_CONTOUR_AREA = 100  # 降低全局检测阈值
            if area > MIN_CONTOUR_AREA:
                valid_detections.append((contour, 0, area))
    
    # 合并相邻的检测框
    if valid_detections:
        valid_detections = merge_nearby_rectangles(valid_detections, merge_threshold=50)
    
    # 绘制检测到的变化区域
    for contour, zone, area in valid_detections:
        # 获取轮廓的边界矩形
        x, y, w, h = cv2.boundingRect(contour)
        
        # 使用区域对应的颜色绘制检测框
        color = DEFAULT_PRECISION_CONFIG.region_colors[zone] if len(roi_regions) > 0 else (0, 255, 255)
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
        
        # 控制台输出检测信息
        if len(roi_regions) > 0:
            logging.info(f"检测到变化 - 区域: {DEFAULT_PRECISION_CONFIG.region_names[zone]}, "
                  f"坐标: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px")
        else:
            logging.info(f"检测到变化区域 - 坐标: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px")
    
    # 输出检测统计
    if not valid_detections:
        logging.info("未检测到显著变化")
    else:
        logging.info(f"总共检测到 {len(valid_detections)} 个变化区域")
        
        if len(roi_regions) > 0:
            for zone in range(4):
                if zone_stats[zone]['count'] > 0:
                    logging.info(f"{DEFAULT_PRECISION_CONFIG.region_names[zone]}: "
                          f"{zone_stats[zone]['count']}个区域, "
                          f"总面积: {int(zone_stats[zone]['total_area'])}px")
    
    # 更新ROI区域面积统计
    if len(roi_regions) >= 3:
        update_roi_areas(valid_detections, roi_regions)
        # 只有检测到变化时才记录ROI时间段数据
        if valid_detections:
            roi_time(roi1_area, roi2_area, roi3_area)
    
    # 更新最新结果图片
    global latest_result_image
    latest_result_image = display_frame.copy()
    
    # 只有检测到变化时才保存到detected_changes文件夹
    if valid_detections:
        # 覆盖模式：使用固定文件夹名
        output_dir = "detected_changes"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 直接保存到detected_changes文件夹，不创建子文件夹
        detection_dir = output_dir
        
        # 保存前景掩码
        mask_path = os.path.join(detection_dir, "foreground_mask.jpg")
        cv2.imwrite(mask_path, fgMask)
        
        # 保存检测信息到文本文件
        info_path = os.path.join(detection_dir, "detection_info.txt")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        with open(info_path, "w", encoding="utf-8") as f:
            f.write(f"检测时间: {timestamp}\n")
            f.write(f"检测图片: {current_image_name}\n")
            f.write(f"检测到 {len(valid_detections)} 个变化区域\n\n")
            
            # 写入每个检测区域的详细信息
            for i, (contour, zone, area) in enumerate(valid_detections):
                x, y, w, h = cv2.boundingRect(contour)
                if len(roi_regions) > 0:
                    f.write(f"区域 #{i+1} - {DEFAULT_PRECISION_CONFIG.region_names[zone]}\n")
                    f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
                else:
                    f.write(f"区域 #{i+1} - 全局检测\n")
                    f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
    
    # 无论是否检测到变化，都更新result文件夹中的最新结果
    result_dir = "result"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    result_path = os.path.join(result_dir, "result.jpg")
    cv2.imwrite(result_path, display_frame,[cv2.IMWRITE_JPEG_QUALITY, 50])
    
    # 调用result_information函数，传递图片编号
    result_information(valid_detections, roi_regions, image_num)
    
    logging.info(f"=== 图片{image_num}检测完成 ===\n")
    return True

def perform_detection_with_current_model(backSub, roi_regions):
    """使用当前背景模型执行检测操作"""
    logging.info(f"\n=== 检测到检测图片变化，开始执行检测 ===")
    
    # 获取检测图片（静默模式，避免重复日志）
    # detection_image = get_first_image_in_folder(DETECTION_FOLDER, silent=True)
    detection_image = os.path.join(DETECTION_FOLDER, "detection_image.jpg")
    if not detection_image:
        logging.error("错误：检测图片文件夹为空，无法执行检测")
        return False
    
    # 读取检测图片
    frame = cv2.imread(detection_image)
    if frame is None:
        logging.error(f"错误：无法读取检测图片 {detection_image}")
        return False
    
    # 检查图片文件大小，只有大于1MB时才继续检测
    # try:
    #     file_size = os.path.getsize(detection_image)
    #     file_size_mb = file_size / (1024 * 1024)  # 转换为MB
        
    #     if file_size < 1024 * 1024:  # 小于1MB
    #         logging.info(f"图片 {os.path.basename(detection_image)} 大小为 {file_size_mb:.2f}MB，小于1MB阈值，跳过本次检测")
    #         return False
    #     else:
    #         frame = cv2.imread(detection_image)
    #         if frame is None:
    #             logging.error(f"错误：无法读取检测图片 {detection_image}")
    #             return False
            
    #         logging.info(f"图片 {os.path.basename(detection_image)} 大小为 {file_size_mb:.2f}MB，满足检测条件")
    # except Exception as e:
    #     logging.error(f"获取图片文件大小失败: {e}")
    #     return False
    
    current_image_name = os.path.basename(detection_image)
    logging.info(f"开始检测图片: {current_image_name}")
    
    # 创建用于显示的彩色图像副本
    display_frame = frame.copy()
    
    # 绘制ROI区域
    draw_roi_polygons(display_frame, roi_regions, [])
    
    # 异物入侵检测 - 只在ROI区域内进行，使用分区精度
    valid_detections = []
    # 存储通过校验的异常区域（轮廓+分区+面积）
    zone_stats = {i: {'count': 0, 'total_area': 0} for i in range(4)}
    # 按4个垂直分区统计异常数量和总面积
    if len(roi_regions) > 0:
        # 创建ROI掩码
        roi_mask = get_combined_roi_mask(frame.shape, roi_regions)
        
        # 1. 获取前景掩码（直接使用彩色图像），学习率设为较小值保持背景稳定
        fgMask = backSub.apply(frame, learningRate=0.01)
        
        # 2. 将前景掩码与ROI掩码进行与运算，只保留ROI区域内的检测结果
        fgMask = cv2.bitwise_and(fgMask, roi_mask)
        
        # 3. 分区域处理 - 使用不同精度配置
        processed_mask = np.zeros_like(fgMask)
        
        for zone in range(4):
            # 创建当前区域的掩码
            zone_height = frame.shape[0] // 4
            y_start = zone * zone_height
            y_end = (zone + 1) * zone_height if zone < 3 else frame.shape[0]
            
            zone_mask = np.zeros_like(fgMask)
            zone_mask[y_start:y_end, :] = 255
            
            # 获取当前区域的前景
            zone_fg = cv2.bitwise_and(fgMask, zone_mask)
            
            # 使用当前区域的精度配置处理
            config = DEFAULT_PRECISION_CONFIG
            
            # 阈值处理
            _, zone_fg = cv2.threshold(zone_fg, config.threshold_values[zone], 255, cv2.THRESH_BINARY)
            
            # 形态学操作
            kernel_size = config.morph_kernel_sizes[zone]
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
            zone_fg = cv2.morphologyEx(zone_fg, cv2.MORPH_OPEN, kernel)
            
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                                    (kernel_size[0] + 2, kernel_size[1] + 2))
            zone_fg = cv2.morphologyEx(zone_fg, cv2.MORPH_CLOSE, kernel_close)
            
            # 合并到总掩码
            processed_mask = cv2.bitwise_or(processed_mask, zone_fg)
        
        # 4. 寻找轮廓（变化区域）
        contours, _ = cv2.findContours(processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fgMask = processed_mask  # 更新显示用的掩码
    else:
        logging.warning("警告：没有设置ROI区域，使用全局检测")
        # 如果没有选择ROI，使用全局检测（原有逻辑）
        fgMask = backSub.apply(frame, learningRate=0.01)
        _, fgMask = cv2.threshold(fgMask, 200, 255, cv2.THRESH_BINARY)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)
        
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_CLOSE, kernel_close)
        
        contours, _ = cv2.findContours(fgMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 使用精度配置处理检测结果
    for contour in contours:
        if len(roi_regions) > 0:
            # 使用分区精度处理
            is_valid, zone, area = process_contour_with_precision(contour, frame.shape[0], DEFAULT_PRECISION_CONFIG)
            if is_valid:
                valid_detections.append((contour, zone, area))
                zone_stats[zone]['count'] += 1
                zone_stats[zone]['total_area'] += area
        else:
            # 全局检测使用原有逻辑
            area = cv2.contourArea(contour)
            MIN_CONTOUR_AREA = 100  # 降低全局检测阈值
            if area > MIN_CONTOUR_AREA:
                valid_detections.append((contour, 0, area))
    
    # 合并相邻的检测框
    if valid_detections:
        valid_detections = merge_nearby_rectangles(valid_detections, merge_threshold=50)
    
    # 绘制检测到的变化区域
    for contour, zone, area in valid_detections:
        # 获取轮廓的边界矩形
        x, y, w, h = cv2.boundingRect(contour)
        
        # 使用区域对应的颜色绘制检测框
        color = DEFAULT_PRECISION_CONFIG.region_colors[zone] if len(roi_regions) > 0 else (0, 255, 255)
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
        
        # 移除详细标签绘制
        # 原来的标签绘制代码已被注释掉
        
        # 控制台输出检测信息
        if len(roi_regions) > 0:
            logging.info(f"检测到变化 - 区域: {DEFAULT_PRECISION_CONFIG.region_names[zone]}, "
                  f"坐标: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px")
        else:
            logging.info(f"检测到变化区域 - 坐标: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px")
    
    # 输出检测统计
    if not valid_detections:
        logging.info("未检测到显著变化")
    else:
        logging.info(f"总共检测到 {len(valid_detections)} 个变化区域")
    
    # 更新ROI区域面积
    if len(roi_regions) >= 3:
        update_roi_areas(valid_detections, roi_regions)
        # 保存ROI面积到CSV文件
        # save_roi_areas_to_csv(roi1_area, roi2_area, roi3_area)
        # 只有检测到变化时才记录ROI时间段数据
        if valid_detections:
            roi_time(roi1_area, roi2_area, roi3_area)
            pass

    # 更新最新结果图片
    global latest_result_image
    latest_result_image = display_frame.copy()
    
    # 只有检测到变化时才保存到detected_changes文件夹
    if valid_detections:
        # 覆盖模式：使用固定文件夹名
        output_dir = "detected_changes"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 直接保存到detected_changes文件夹，不创建子文件夹
        detection_dir = output_dir
        
        # 保存原始图片
        # original_path = os.path.join(detection_dir, "original.jpg")
        # cv2.imwrite(original_path, frame,[cv2.IMWRITE_JPEG_QUALITY, 50])
        
        # 保存标注后的图片
        # marked_path = os.path.join(detection_dir, "detection_result.jpg")
        # cv2.imwrite(marked_path, display_frame,[cv2.IMWRITE_JPEG_QUALITY, 50])
        
        # 保存前景掩码
        mask_path = os.path.join(detection_dir, "foreground_mask.jpg")
        cv2.imwrite(mask_path, fgMask)
        
        # 保存检测信息到文本文件
        info_path = os.path.join(detection_dir, "detection_info.txt")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        with open(info_path, "w", encoding="utf-8") as f:
            f.write(f"检测时间: {timestamp}\n")
            f.write(f"检测图片: {current_image_name}\n")
            f.write(f"检测到 {len(valid_detections)} 个变化区域\n\n")
            
            # 写入每个检测区域的详细信息
            for i, (contour, zone, area) in enumerate(valid_detections):
                x, y, w, h = cv2.boundingRect(contour)
                if len(roi_regions) > 0:
                    f.write(f"区域 #{i+1} - {DEFAULT_PRECISION_CONFIG.region_names[zone]}\n")
                    f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
                else:
                    f.write(f"区域 #{i+1} - 全局检测\n")
                    f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
        


    # 无论是否检测到变化，都更新result文件夹中的最新结果
    result_dir = "result"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    result_path = os.path.join(result_dir, "result.jpg")
    cv2.imwrite(result_path, display_frame,[cv2.IMWRITE_JPEG_QUALITY, 50])
    
    result_information(valid_detections, roi_regions)

    logging.info("=== 自动检测完成 ===\n")
    return True

def file_monitor_thread():
    """文件监控线程函数--四个文件/文件夹的修改时间监控"""
    global background_last_modified, detection_last_modified, roi_last_modified, image_num_last_modified, current_image_num, monitoring_active
    global backSub_global, roi_regions_global
    
    logging.info("=== 文件监控线程启动 ===")
    logging.info(f"背景图片检查间隔: {BACKGROUND_CHECK_INTERVAL} 秒")
    logging.info(f"检测图片检查间隔: {DETECTION_CHECK_INTERVAL} 秒")
    logging.info(f"ROI坐标文件检查间隔: {ROI_CHECK_INTERVAL} 秒")
    logging.info(f"image_num.txt文件检查间隔: {DETECTION_CHECK_INTERVAL} 秒")
    
    background_check_counter = 0
    detection_check_counter = 0
    roi_check_counter = 0  # 新增：ROI文件检查计数器
    image_num_check_counter = 0  # 新增：image_num文件检查计数器
    
    while monitoring_active:
        try:
            # 每秒检查一次，但根据计数器决定是否执行具体检查
            time.sleep(1)
            background_check_counter += 1
            detection_check_counter += 1
            roi_check_counter += 1  # 新增：ROI计数器递增
            image_num_check_counter += 1  # 新增：image_num计数器递增
            
            # 检查背景图片（每30秒检查一次）
            if background_check_counter >= BACKGROUND_CHECK_INTERVAL:
                background_check_counter = 0
                
                background_image = get_first_image_in_folder(BACKGROUND_FOLDER, silent=True)
                if background_image:
                    current_modified = get_file_modified_time(background_image)
                    if current_modified and current_modified != background_last_modified:
                        logging.info(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 检测到背景图片变化")
                        
                        if backSub_global and update_background_model(backSub_global):
                            background_last_modified = current_modified
                            logging.info(f"背景建模更新成功，新的修改时间: {time.ctime(current_modified)}")
                        else:
                            logging.error("背景建模更新失败")
            
            # 检查image_num.txt文件（每1秒检查一次）
            if image_num_check_counter >= DETECTION_CHECK_INTERVAL:
                image_num_check_counter = 0
                
                image_num_file = os.path.join(DETECTION_FOLDER, "image_num.txt")
                if os.path.exists(image_num_file):
                    current_modified = get_file_modified_time(image_num_file)
                    if current_modified and current_modified != image_num_last_modified:
                        logging.info(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 检测到image_num.txt文件变化")
                        
                        # 读取新的图片编号
                        new_image_num = read_image_num_from_file()
                        if new_image_num is not None and new_image_num != current_image_num:
                            logging.info(f"图片编号变更: {current_image_num} -> {new_image_num}")
                            current_image_num = new_image_num
                            
                            # 根据编号读取对应的检测图片
                            detection_image = os.path.join(DETECTION_FOLDER, f"detection_image{new_image_num}.jpg")
                            if os.path.exists(detection_image):
                                logging.info(f"开始处理图片: {detection_image}")
                                
                                # 对检测图片进行降分辨率处理，使用带编号的文件名
                                detection_image_low_path = os.path.join(DETECTION_FOLDER, f"detection_image_low{new_image_num}.jpg")
                                if image_low(detection_image, detection_image_low_path):
                                    logging.info(f"检测图片降分辨率完成: {detection_image_low_path}")
                                else:
                                    logging.warning("检测图片降分辨率失败")
                                
                                # 执行检测，传递图片编号用于生成带编号的CSV文件
                                if backSub_global and perform_detection_with_current_model_and_num(backSub_global, roi_regions_global, detection_image, new_image_num):
                                    # 生成image_num_low.txt文件
                                    write_image_num_low_file(new_image_num)
                                    logging.info(f"图片{new_image_num}处理完成")
                                else:
                                    logging.error(f"图片{new_image_num}自动检测失败")
                            else:
                                logging.error(f"检测图片不存在: {detection_image}")
                        
                        image_num_last_modified = current_modified
            
            # 检查ROI坐标文件（每30秒检查一次）
            if roi_check_counter >= ROI_CHECK_INTERVAL:
                roi_check_counter = 0
                
                if os.path.exists(ROI_CSV_FILE):
                    current_modified = get_file_modified_time(ROI_CSV_FILE)
                    if current_modified and current_modified != roi_last_modified:
                        logging.info(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 检测到ROI坐标文件变化")
                        
                        # 重新加载ROI区域数据
                        try:
                            new_roi_regions = load_roi_from_csv(ROI_CSV_FILE)
                            if new_roi_regions:
                                roi_regions_global = new_roi_regions.copy()
                                roi_last_modified = current_modified
                                logging.info(f"ROI区域数据重新加载成功，共加载 {len(roi_regions_global)} 个区域")
                                logging.info(f"ROI文件新的修改时间: {time.ctime(current_modified)}")
                            else:
                                logging.error("ROI区域数据重新加载失败：未能加载有效的ROI数据")
                        except Exception as e:
                            logging.error(f"ROI区域数据重新加载失败: {e}")
                    
        except Exception as e:
            logging.error(f"文件监控线程错误: {e}")
            continue
    
    logging.info("=== 文件监控线程结束 ===")

def start_file_monitoring():
    """X-初始化文件修改时间＋启动文件监控"""
    global background_last_modified, detection_last_modified, roi_last_modified, image_num_last_modified, current_image_num, monitoring_active, monitor_thread
    
    # 初始化文件修改时间（使用静默模式避免重复日志）
    background_image = get_first_image_in_folder(BACKGROUND_FOLDER, silent=True)
    detection_image = os.path.join(DETECTION_FOLDER, "detection_image.jpg")
    
    if background_image:
        background_last_modified = get_file_modified_time(background_image)
        logging.info(f"初始背景图片修改时间: {time.ctime(background_last_modified) if background_last_modified else 'Unknown'}")
    else:
        logging.warning("警告：背景图片文件夹为空")
        background_last_modified = None
    
    if detection_image:
        detection_last_modified = get_file_modified_time(detection_image)
        logging.info(f"初始检测图片修改时间: {time.ctime(detection_last_modified) if detection_last_modified else 'Unknown'}")
    else:
        logging.warning("警告：检测图片文件夹为空")
        detection_last_modified = None
    
    # 初始化ROI坐标文件修改时间
    if os.path.exists(ROI_CSV_FILE):
        roi_last_modified = get_file_modified_time(ROI_CSV_FILE)
        logging.info(f"初始ROI坐标文件修改时间: {time.ctime(roi_last_modified) if roi_last_modified else 'Unknown'}")
    else:
        logging.warning(f"警告：ROI坐标文件 '{ROI_CSV_FILE}' 不存在")
        roi_last_modified = None
    
    # 初始化image_num.txt文件修改时间
    image_num_file = os.path.join(DETECTION_FOLDER, "image_num.txt")
    if os.path.exists(image_num_file):
        image_num_last_modified = get_file_modified_time(image_num_file)
        current_image_num = read_image_num_from_file()
        logging.info(f"初始image_num.txt文件修改时间: {time.ctime(image_num_last_modified) if image_num_last_modified else 'Unknown'}")
        logging.info(f"当前图片编号: {current_image_num}")
    else:
        logging.warning(f"警告：image_num.txt文件不存在: {image_num_file}")
        image_num_last_modified = None
        current_image_num = None
    
    # 启动监控线程
    monitoring_active = True
    monitor_thread = threading.Thread(target=file_monitor_thread, daemon=True)
    monitor_thread.start()
    
    logging.info("文件监控已启动")

def stop_file_monitoring():
    """停止文件监控"""
    global monitoring_active, monitor_thread
    
    if monitoring_active:
        monitoring_active = False
        if monitor_thread and monitor_thread.is_alive():
            monitor_thread.join(timeout=2)
        logging.info("文件监控已停止")



def get_combined_roi_mask(frame_shape, roi_regions):
    """
    根据多个ROI区域创建组合掩码
    """
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    
    for roi_points in roi_regions:
        if len(roi_points) >= 3:
            # 创建多边形掩码
            points = np.array(roi_points, dtype=np.int32)
            cv2.fillPoly(mask, [points], 255)
    
    return mask

def draw_roi_polygons(img, roi_regions, colors=None):
    """
    在图像上绘制多边形ROI区域
    """
    if colors is None:
        colors = [(0, 0, 255), (255, 0, 0), (0, 255, 0)]  # 红色、蓝色、绿色
    
    # 防止除零错误：确保colors不为空
    if not colors or len(colors) == 0:
        logging.warning("警告：colors参数为空，使用默认颜色")
        colors = [(0, 0, 255), (255, 0, 0), (0, 255, 0)]  # 红色、蓝色、绿色
    
    # 绘制ROI区域
    for i, roi_points in enumerate(roi_regions):
        if len(roi_points) >= 3:
            color = colors[i % len(colors)]
            points = np.array(roi_points, dtype=np.int32)
            
            # 绘制多边形轮廓
            cv2.polylines(img, [points], True, color, 2)
            
            # 绘制半透明填充
            overlay = img.copy()
            cv2.fillPoly(overlay, [points], color)
            cv2.addWeighted(img, 0.9, overlay, 0.1, 0, img)
# # 方式1：使用返回值
# result = draw_roi_polygons(img.copy(), roi_regions)  # 不修改原图
# # 方式2：使用副作用
# draw_roi_polygons(img, roi_regions)  # 直接修改原图           




def draw_dashed_line(img, pt1, pt2, color, thickness):
    """
    绘制虚线
    """
    dist = np.sqrt((pt2[0]-pt1[0])**2 + (pt2[1]-pt1[1])**2)
    dash_length = 10
    gap_length = 5
    num_dashes = int(dist / (dash_length + gap_length))
    
    for i in range(num_dashes):
        start_ratio = i * (dash_length + gap_length) / dist
        end_ratio = (i * (dash_length + gap_length) + dash_length) / dist
        if end_ratio > 1:
            end_ratio = 1
        start_pt = (int(pt1[0] + (pt2[0]-pt1[0])*start_ratio), 
                   int(pt1[1] + (pt2[1]-pt1[1])*start_ratio))
        end_pt = (int(pt1[0] + (pt2[0]-pt1[0])*end_ratio), 
                 int(pt1[1] + (pt2[1]-pt1[1])*end_ratio))
        cv2.line(img, start_pt, end_pt, color, thickness)

def merge_nearby_rectangles(valid_detections, merge_threshold=50):
    """
    合并相邻且重叠的矩形框
    
    Args:
        valid_detections: 检测到的有效变化区域列表，格式为 [(contour, zone, area), ...]
        merge_threshold: 合并阈值，两个矩形框的距离小于此值时进行合并
    
    Returns:
        merged_detections: 合并后的检测结果列表
    """
    if len(valid_detections) <= 1:
        return valid_detections
    
    # 将检测结果转换为矩形框格式 (x, y, w, h, zone, area, contour)
    rectangles = []
    for contour, zone, area in valid_detections:
        x, y, w, h = cv2.boundingRect(contour)
        rectangles.append((x, y, w, h, zone, area, contour))
    
    # 合并相邻的矩形框
    merged = []
    used = [False] * len(rectangles)
    
    for i in range(len(rectangles)):
        if used[i]:
            continue
            
        # 当前矩形框
        x1, y1, w1, h1, zone1, area1, contour1 = rectangles[i]
        merged_rect = [x1, y1, x1 + w1, y1 + h1]  # [x_min, y_min, x_max, y_max]
        merged_area = area1
        merged_zone = zone1
        merged_contours = [contour1]
        used[i] = True
        
        # 查找需要合并的矩形框
        changed = True
        while changed:
            changed = False
            for j in range(len(rectangles)):
                if used[j]:
                    continue
                    
                x2, y2, w2, h2, zone2, area2, contour2 = rectangles[j]
                
                # 计算两个矩形框的距离
                # 检查是否相邻或重叠
                rect1 = (merged_rect[0], merged_rect[1], 
                        merged_rect[2] - merged_rect[0], merged_rect[3] - merged_rect[1])
                rect2 = (x2, y2, w2, h2)
                
                if should_merge_rectangles(rect1, rect2, merge_threshold):
                    # 合并矩形框
                    merged_rect[0] = min(merged_rect[0], x2)  # x_min
                    merged_rect[1] = min(merged_rect[1], y2)  # y_min
                    merged_rect[2] = max(merged_rect[2], x2 + w2)  # x_max
                    merged_rect[3] = max(merged_rect[3], y2 + h2)  # y_max
                    
                    merged_area += area2
                    # 使用精度更高的zone（数值更大的zone）
                    merged_zone = max(merged_zone, zone2)
                    merged_contours.append(contour2)
                    used[j] = True
                    changed = True
        
        # 创建合并后的轮廓（使用边界矩形）
        x_merged = merged_rect[0]
        y_merged = merged_rect[1]
        w_merged = merged_rect[2] - merged_rect[0]
        h_merged = merged_rect[3] - merged_rect[1]
        
        # 创建合并后的矩形轮廓
        merged_contour = np.array([
            [[x_merged, y_merged]],
            [[x_merged + w_merged, y_merged]],
            [[x_merged + w_merged, y_merged + h_merged]],
            [[x_merged, y_merged + h_merged]]
        ], dtype=np.int32)
        
        merged.append((merged_contour, merged_zone, merged_area))
    
    logging.info(f"矩形框合并：{len(valid_detections)} -> {len(merged)}")
    return merged

def should_merge_rectangles(rect1, rect2, threshold):
    """
    判断两个矩形框是否应该合并
    
    Args:
        rect1: (x, y, w, h) 第一个矩形框
        rect2: (x, y, w, h) 第二个矩形框
        threshold: 合并阈值
    
    Returns:
        bool: 是否应该合并
    """
    x1, y1, w1, h1 = rect1
    x2, y2, w2, h2 = rect2
    
    # 计算两个矩形框的中心点
    center1_x, center1_y = x1 + w1/2, y1 + h1/2
    center2_x, center2_y = x2 + w2/2, y2 + h2/2
    
    # 计算中心点距离
    distance = np.sqrt((center1_x - center2_x)**2 + (center1_y - center2_y)**2)
    
    # 如果距离小于阈值，则合并
    if distance < threshold:
        return True
    
    # 检查是否重叠
    if (x1 < x2 + w2 and x1 + w1 > x2 and 
        y1 < y2 + h2 and y1 + h1 > y2):
        return True
    
    # 检查是否相邻（在阈值范围内）
    # 水平相邻
    if (abs(y1 - y2) < threshold and abs(h1 - h2) < threshold and
        (abs(x1 + w1 - x2) < threshold or abs(x2 + w2 - x1) < threshold)):
        return True
    
    # 垂直相邻
    if (abs(x1 - x2) < threshold and abs(w1 - w2) < threshold and
        (abs(y1 + h1 - y2) < threshold or abs(y2 + h2 - y1) < threshold)):
        return True
    
    return False

def get_precision_zone(y_coord, frame_height, total_zones=4):
    """根据Y坐标确定精度区域（0-3，从上到下）"""
    zone_height = frame_height // total_zones
    zone = min(y_coord // zone_height, total_zones - 1)
    return int(zone)

def get_highest_precision_zone(contour, frame_height):
    """获取轮廓跨越的最高精度区域（精度最高的区域）"""
    # 获取轮廓的边界框
    x, y, w, h = cv2.boundingRect(contour)
    
    # 计算轮廓跨越的所有区域
    top_zone = get_precision_zone(y, frame_height)
    bottom_zone = get_precision_zone(y + h - 1, frame_height)
    
    # 返回精度最高的区域（数字越大精度越高）
    return max(top_zone, bottom_zone)

# def draw_precision_zone_lines(img, roi_regions, frame_height, config):
#     """在ROI区域内绘制精度分区虚线"""
#     if not roi_regions:
#         return
    
#     zone_height = frame_height // 4  # 整个图像高度的1/4
    
#     # 为每个ROI区域绘制分区线
#     for roi_points in roi_regions:
#         if len(roi_points) < 3:
#             continue
            
#         # 创建ROI掩码
#         mask = np.zeros((frame_height, img.shape[1]), dtype=np.uint8)
#         points = np.array(roi_points, dtype=np.int32)
#         cv2.fillPoly(mask, [points], 255)
        
#         # 绘制三条分区线（分为4个区域）
#         for i in range(1, 4):
#             y_line = zone_height * i
            
#             # 找到该水平线与ROI的交点
#             line_mask = np.zeros_like(mask)
#             cv2.line(line_mask, (0, y_line), (img.shape[1], y_line), 255, 1)
            
#             # 获取交点 - 只在ROI区域内绘制虚线
#             intersection = cv2.bitwise_and(mask, line_mask)
#             contours, _ = cv2.findContours(intersection, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
#             # 在交点处绘制虚线
#             for contour in contours:
#                 if len(contour) >= 2:
#                     # 获取轮廓的最左和最右点
#                     leftmost = tuple(contour[contour[:, :, 0].argmin()][0])
#                     rightmost = tuple(contour[contour[:, :, 0].argmax()][0])
                    
#                     # 绘制虚线
#                     draw_dashed_line(img, leftmost, rightmost, config.region_colors[i-1], 1)
                    
#                     # 在线的左端添加区域标签
#                     label = f"{config.region_names[i-1]}"
#                     cv2.putText(img, label, (leftmost[0] + 5, leftmost[1] - 5),
#                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, config.region_colors[i-1], 1)

def process_contour_with_precision(contour, frame_height, config):
    """根据轮廓所在区域的精度配置处理轮廓"""
    # 获取轮廓的最高精度区域
    zone = get_highest_precision_zone(contour, frame_height)
    
    # 使用该区域的精度配置
    min_area = config.min_contour_areas[zone]
    area = cv2.contourArea(contour)
    
    # 判断是否满足该区域的精度要求
    if area >= min_area:
        return True, zone, area
    else:
        return False, zone, area

def update_roi_areas(valid_detections, roi_regions):
    """简单更新ROI1、ROI2、ROI3的异物总面积"""
    global roi1_area, roi2_area, roi3_area
    
    # 重置面积
    roi1_area = 0
    roi2_area = 0
    roi3_area = 0
    
    # 如果ROI区域数量不够，直接返回
    if len(roi_regions) < 3:
        return
    
    # 遍历所有检测到的轮廓
    for contour, zone, area in valid_detections:
        # 获取轮廓中心点
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            
            # 检查中心点在哪个ROI区域内
            for i in range(min(3, len(roi_regions))):
                if len(roi_regions[i]) >= 3:
                    # 检查点是否在多边形内
                    result = cv2.pointPolygonTest(np.array(roi_regions[i], dtype=np.int32), (cx, cy), False)
                    if result >= 0:  # 点在多边形内或边界上
                        if i == 0:
                            roi1_area += area
                        elif i == 1:
                            roi2_area += area
                        elif i == 2:
                            roi3_area += area
                        break
    
    # 打印更新结果
    logging.info(f"ROI面积更新: ROI1={roi1_area:.0f}px, ROI2={roi2_area:.0f}px, ROI3={roi3_area:.0f}px")

def result_information(valid_detections, roi_regions, image_num=None):
    """
    -x面积和坐标信息
    记录每次检测的详细信息到result_information.csv文件中
    每次检测都会覆盖文件，只保留最新的检测结果
    
    参数:
    valid_detections: 检测到的有效变化区域列表，格式为 [(contour, zone, area), ...]
    roi_regions: ROI区域坐标列表
    image_num: 图片编号，用于生成带编号的CSV文件名
    
    注意：存储的坐标数据会乘以RESOLUTION_SCALE，转换为降分辨率坐标
    """
    global roi1_area, roi2_area, roi3_area
    
    if image_num is not None:
        csv_filename = f"result_information{image_num}.csv"
    else:
        csv_filename = "result_information.csv"
    now = datetime.now()
    detection_time = now.strftime("%Y-%m-%d %H:%M:%S")
    
    # 准备要写入的数据行
    data_rows = []
    
    # 为每个ROI区域创建记录
    for roi_id in range(min(3, len(roi_regions))):
        # 获取当前ROI区域的总面积
        if roi_id == 0:
            total_area = roi1_area
        elif roi_id == 1:
            total_area = roi2_area
        elif roi_id == 2:
            total_area = roi3_area
        else:
            total_area = 0
        
        # 收集该ROI区域内的所有变化区域坐标
        roi_detections = []
        
        for contour, zone, area in valid_detections:
            # 获取轮廓中心点
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                
                # 检查中心点是否在当前ROI区域内
                if len(roi_regions[roi_id]) >= 3:
                    result = cv2.pointPolygonTest(np.array(roi_regions[roi_id], dtype=np.int32), (cx, cy), False)
                    if result >= 0:  # 点在多边形内或边界上
                        # 获取轮廓的四个角点坐标（边界矩形的四个角点）
                        x, y, w, h = cv2.boundingRect(contour)
                        
                        # 将坐标乘以RESOLUTION_SCALE，转换为降分辨率坐标
                        x_scaled = int(x * RESOLUTION_SCALE)
                        y_scaled = int(y * RESOLUTION_SCALE)
                        w_scaled = int(w * RESOLUTION_SCALE)
                        h_scaled = int(h * RESOLUTION_SCALE)
                        
                        four_points = f"({x_scaled},{y_scaled});({x_scaled+w_scaled},{y_scaled});({x_scaled+w_scaled},{y_scaled+h_scaled});({x_scaled},{y_scaled+h_scaled})"
                        roi_detections.append(four_points)
        
        # 将该ROI区域的所有变化区域坐标合并为一个字符串
        coordinates_str = "|".join(roi_detections) if roi_detections else "无变化"
        
        # 创建数据行
        data_row = {
            'ROI区域': f'ROI{roi_id + 1}',
            '检测时间': detection_time,
            '检测总面积': int(total_area),
            '变化区域坐标': coordinates_str
        }
        data_rows.append(data_row)
    
    try:
        # 以写入模式打开文件（覆盖原有内容）
        with open(csv_filename, 'w', newline='', encoding='utf-8-sig') as csvfile:
            fieldnames = ['ROI区域', '检测时间', '检测总面积', '变化区域坐标']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # 写入表头
            writer.writeheader()
            
            # 写入当前检测的数据行
            for data_row in data_rows:
                writer.writerow(data_row)
                
    except Exception as e:
        logging.error(f"保存检测信息时出错: {e}")

def image_low(input_image_path, output_image_path, scale_factor=RESOLUTION_SCALE):
    """
    降低图片分辨率
    
    Args:
        input_image_path: 输入图片路径
        output_image_path: 输出图片路径
        scale_factor: 缩放倍数，默认使用全局变量RESOLUTION_SCALE
    
    Returns:
        bool: 是否成功处理
    """
    try:
        # 读取原始图片
        original_image = cv2.imread(input_image_path)
        if original_image is None:
            logging.error(f"无法读取图片: {input_image_path}")
            return False
        
        # 获取原始尺寸
        original_height, original_width = original_image.shape[:2]
        
        # 计算新的尺寸
        new_width = int(original_width * scale_factor)
        new_height = int(original_height * scale_factor)
        
        # 使用INTER_AREA插值方法进行缩小（适合图像缩小）
        resized_image = cv2.resize(original_image, (new_width, new_height), interpolation=cv2.INTER_AREA)
        
        # 保存降分辨率后的图片
        success = cv2.imwrite(output_image_path, resized_image, [cv2.IMWRITE_JPEG_QUALITY, 50])
        
        if success:
            logging.info(f"图片降分辨率成功: {original_width}x{original_height} -> {new_width}x{new_height}")
            logging.info(f"输出路径: {output_image_path}")
            return True
        else:
            logging.error(f"保存降分辨率图片失败: {output_image_path}")
            return False
            
    except Exception as e:
        logging.error(f"图片降分辨率处理失败: {e}")
        return False

def main():
    global backSub_global, roi_regions_global  # 添加全局变量引用
    
    # 颜色定义（BGR格式）- 移到开头
    COLOR_CHANGE_BOX = (0, 255, 255)    # 黄色 - 画面变化框
    # COLOR_ROI_BOX = (0, 255, 0)         # 绿色 - ROI区域框
    # COLOR_TEXT_BG = (0, 0, 0)           # 黑色 - 文字背景
    # COLOR_TEXT = (255, 255, 255)        # 白色 - 文字
    
    # 创建背景减除器（直接使用彩色图像的MOG2算法）
    logging.info("初始化背景减除器...")
    backSub = cv2.createBackgroundSubtractorMOG2(history=50,varThreshold=200, detectShadows=False)
    
    backSub.setBackgroundRatio(0.8)  # 设置背景比率
    backSub.setNMixtures(2)          # 设置高斯混合数
    
    # 设置全局背景减除器引用
    backSub_global = backSub

    # 验证文件夹结构并获取图片路径和ROI坐标
    is_valid, background_files, detection_image_path, roi_regions = validate_folder_structure()
    if not is_valid:
        logging.error("文件夹结构验证失败，请检查文件夹和图片")
        return
    
    # 读取第一张背景图片获取尺寸信息
    first_background_image = background_files[0]
    first_frame = cv2.imread(first_background_image)
    if first_frame is None:
        logging.error(f"错误：无法读取背景图片 {first_background_image}")
        return
    
    # 获取图片的原始尺寸
    original_height, original_width = first_frame.shape[:2]
    
    logging.info(f"图片原始分辨率: {original_width} x {original_height}")
    logging.info(f"成功加载 {len(roi_regions)} 个ROI区域")
    logging.info(f"背景建模将使用: {len(background_files)} 张图片")
    logging.info(f"检测图片: {os.path.basename(detection_image_path)}")
    
    # 检查ROI区域数量
    if len(roi_regions) < max_roi_count:
        logging.warning(f"警告：ROI区域数量不足，期望 {max_roi_count} 个，实际 {len(roi_regions)} 个")
    
    # 保存ROI区域到全局变量
    roi_regions_global = roi_regions.copy()
    
    # 执行背景建模
    build_background_model(backSub, background_files, len(background_files))
    
    # 启动文件监控
    start_file_monitoring()
    
    logging.info("=== 开始单张图片检测 + 文件监控 ===")
    logging.info("ROI区域从CSV文件加载完成，开始检测图片...")
    logging.info("使用彩色图像进行背景减除和异物入侵检测")
    logging.info(f"检测图片: {os.path.basename(detection_image_path)}")
    logging.info("文件监控功能已启动：")
    logging.info(f"  - 背景图片监控间隔: {BACKGROUND_CHECK_INTERVAL} 秒")
    logging.info(f"  - 检测图片监控间隔: {DETECTION_CHECK_INTERVAL} 秒")
    logging.info(f"  - ROI坐标文件监控间隔: {ROI_CHECK_INTERVAL} 秒")
    logging.info("按 'q' 键退出程序")
    logging.info("=======================")
    
    # 创建保存图片的主目录
    output_dir = "detected_changes"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 读取检测图片
    frame = cv2.imread(detection_image_path)
    if frame is None:
        logging.error(f"错误：无法读取检测图片 {detection_image_path}")
        # stop_file_monitoring()
        cv2.destroyAllWindows()#关闭所有由 OpenCV 创建的窗口-这行可能是多余的
        return
    
     #新加的  # 检查图片文件大小，只有大于1MB时才继续检测
    # try:
    #     file_size = os.path.getsize(detection_image_path)
    #     file_size_mb = file_size / (1024 * 1024)  # 转换为MB
        
    #     if file_size < 1024 * 1024:  # 小于1MB
    #         logging.info(f"图片 {os.path.basename(detection_image_path)} 大小为 {file_size_mb:.2f}MB，小于1MB阈值，跳过本次检测")
    #         return False
    #     else:
    #         logging.info(f"图片 {os.path.basename(detection_image_path)} 大小为 {file_size_mb:.2f}MB，满足检测条件")
    # except Exception as e:
    #     logging.error(f"获取图片文件大小失败: {e}")
    #     return False
    #新加的
    current_image_name = os.path.basename(detection_image_path)
    logging.info(f"开始检测图片: {current_image_name}")
    
    # 对检测图片进行降分辨率处理
    detection_image_low_path = os.path.join(DETECTION_FOLDER, "detection_image_low.jpg")
    if image_low(detection_image_path, detection_image_low_path):
        logging.info(f"检测图片降分辨率完成: {detection_image_low_path}")
    else:
        logging.warning("检测图片降分辨率失败，继续使用原图")
    
    # 最小轮廓面积阈值（过滤掉太小的噪声）
    # MIN_CONTOUR_AREA = 100  # 降低阈值，更容易检测到变化
    
    # 检测阶段 - 处理一次并显示结果
    logging.info("正在处理检测图片...")
    
    # 创建用于显示的彩色图像副本
    display_frame = frame.copy()
    
    # 绘制ROI区域
    draw_roi_polygons(display_frame, roi_regions)
    
    # 异物入侵检测 - 只在ROI区域内进行，使用分区精度
    if len(roi_regions) > 0:
        # 创建ROI掩码
        roi_mask = get_combined_roi_mask(frame.shape, roi_regions)
        
        # 1. 获取前景掩码（直接使用彩色图像），学习率设为较小值保持背景稳定
        fgMask = backSub.apply(frame, learningRate=0.01)
        
        # 2. 将前景掩码与ROI掩码进行与运算，只保留ROI区域内的检测结果
        fgMask = cv2.bitwise_and(fgMask, roi_mask)
        
        # 3. 分区域处理 - 使用不同精度配置
        processed_mask = np.zeros_like(fgMask)
        # 新数组 processed_mask 的形状和数据类型与 fgMask 数组一模一样新数组中的所有元素都会被初始化为 0
        for zone in range(4):
            # 创建当前区域的掩码
            # 防止除零错误
            if frame.shape[0] <= 0:
                logging.warning(f"警告：图片高度无效 ({frame.shape[0]})，跳过分区处理")
                break
            
            zone_height = frame.shape[0] // 4
            y_start = zone * zone_height
            y_end = (zone + 1) * zone_height if zone < 3 else frame.shape[0]
            
            # 创建当前区域的掩码
            zone_mask = np.zeros_like(fgMask)
            zone_mask[y_start:y_end, :] = 255
            
            # 获取当前区域的前景
            zone_fg = cv2.bitwise_and(fgMask, zone_mask)
            
            # 使用当前区域的精度配置处理
            config = DEFAULT_PRECISION_CONFIG
            
            # 阈值处理-当像素值超过阈值时，将被设为 255（白色）
            _, zone_fg = cv2.threshold(zone_fg, config.threshold_values[zone], 255, cv2.THRESH_BINARY)
            
            # 形态学操作
            kernel_size = config.morph_kernel_sizes[zone]
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel_size)
            zone_fg = cv2.morphologyEx(zone_fg, cv2.MORPH_OPEN, kernel)
            
            kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, 
                                                    (kernel_size[0] + 2, kernel_size[1] + 2))
            zone_fg = cv2.morphologyEx(zone_fg, cv2.MORPH_CLOSE, kernel_close)
            
            # 合并到总掩码
            processed_mask = cv2.bitwise_or(processed_mask, zone_fg)
        
        # 4. 寻找轮廓（变化区域）
        contours, _ = cv2.findContours(processed_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fgMask = processed_mask  # 更新显示用的掩码
    else:
        # 如果没有选择ROI，使用全局检测（原有逻辑）
        fgMask = backSub.apply(frame, learningRate=0.01)
        _, fgMask = cv2.threshold(fgMask, 200, 255, cv2.THRESH_BINARY)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)
        
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_CLOSE, kernel_close)
        
        contours, _ = cv2.findContours(fgMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 使用精度配置处理检测结果
    # 创建一个列表来存储所有检测到的变化区域-1.根据轮廓2.根据zone区域
    valid_detections = []
    zone_stats = {i: {'count': 0, 'total_area': 0} for i in range(4)}
    
    for contour in contours:
        if len(roi_regions) > 0:
            # 使用分区精度处理
            is_valid, zone, area = process_contour_with_precision(contour, frame.shape[0], DEFAULT_PRECISION_CONFIG)
            if is_valid:
                valid_detections.append((contour, zone, area))
                zone_stats[zone]['count'] += 1
                zone_stats[zone]['total_area'] += area
        else:
            # 全局检测使用原有逻辑
            area = cv2.contourArea(contour)
            MIN_CONTOUR_AREA = 100  # 降低全局检测阈值
            if area > MIN_CONTOUR_AREA:
                valid_detections.append((contour, 0, area))
    
    # 合并相邻的检测框
    if valid_detections:
        valid_detections = merge_nearby_rectangles(valid_detections, merge_threshold=10)
    
    # 绘制检测到的变化区域
    for contour, zone, area in valid_detections:
        # 获取轮廓的边界矩形
        x, y, w, h = cv2.boundingRect(contour)
        
        # 使用区域对应的颜色绘制检测框
        color = DEFAULT_PRECISION_CONFIG.region_colors[zone] if len(roi_regions) > 0 else COLOR_CHANGE_BOX
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
        
        # 移除详细标签绘制
        # 原来的标签绘制代码已被注释掉
        
        # 控制台输出检测信息
        if len(roi_regions) > 0:
            logging.info(f"检测到变化 - 区域: {DEFAULT_PRECISION_CONFIG.region_names[zone]}, "
                  f"坐标: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px")
        else:
            logging.info(f"检测到变化区域 - 坐标: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px")
    
    # 输出检测统计
    if not valid_detections:
        logging.info("未检测到显著变化")
    else:
        logging.info(f"总共检测到 {len(valid_detections)} 个变化区域")
    
    # 更新ROI区域面积
    if len(roi_regions) >= 3:
        update_roi_areas(valid_detections, roi_regions)
        # 保存ROI面积到CSV文件
        # save_roi_areas_to_csv(roi1_area, roi2_area, roi3_area)
        #只有检测到变化时才记录ROI时间段数据
        if valid_detections:
            roi_time(roi1_area, roi2_area, roi3_area)
    # 更新最新结果图片
    global latest_result_image
    latest_result_image = display_frame.copy()
    
    # 绘制精度分区线只有检测到变化时才保存到detected_changes文件夹
    if valid_detections:
        # 覆盖模式：使用固定文件夹名
        output_dir = "detected_changes"
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 直接保存到detected_changes文件夹，不创建子文件夹
        detection_dir = output_dir
        
        # 保存原始图片
        # original_path = os.path.join(detection_dir, "original.jpg")
        # cv2.imwrite(original_path, frame,[cv2.IMWRITE_JPEG_QUALITY, 50])
        
        # 保存标注后的图片
        # marked_path = os.path.join(detection_dir, "detection_result.jpg")
        # cv2.imwrite(marked_path, display_frame,[cv2.IMWRITE_JPEG_QUALITY, 50])
        
        # 保存前景掩码
        mask_path = os.path.join(detection_dir, "foreground_mask.jpg")
        cv2.imwrite(mask_path, fgMask)
        
        # 保存检测信息到文本文件
        info_path = os.path.join(detection_dir, "detection_info.txt")
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        with open(info_path, "w", encoding="utf-8") as f:
            f.write(f"检测时间: {timestamp}\n")
            f.write(f"检测图片: {current_image_name}\n")
            f.write(f"检测到 {len(valid_detections)} 个变化区域\n\n")
            
            # 写入每个检测区域的详细信息
            for i, (contour, zone, area) in enumerate(valid_detections):
                x, y, w, h = cv2.boundingRect(contour)
                if len(roi_regions) > 0:
                    f.write(f"区域 #{i+1} - {DEFAULT_PRECISION_CONFIG.region_names[zone]}\n")
                    f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
                else:
                    f.write(f"区域 #{i+1} - 全局检测\n")
                    f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
        

    
    # 无论是否检测到变化，都更新result文件夹中的最新结果
    result_dir = "result"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    result_path = os.path.join(result_dir, "result.jpg")
    cv2.imwrite(result_path, display_frame,[cv2.IMWRITE_JPEG_QUALITY, 50])
    
    # 绘制精度分区线
    # if len(roi_regions) > 0:
    #     draw_precision_zone_lines(display_frame, roi_regions, original_height, DEFAULT_PRECISION_CONFIG)
    
	
    result_information(valid_detections, roi_regions)
    # 停止文件监控
    # stop_file_monitoring()  # 注释掉这行
    
    # 添加主循环保持程序运行
    try:
        while True:
            time.sleep(0.8)  # 每秒检查一次
            # 文件监控线程会在后台自动处理文件变化
    except KeyboardInterrupt:
        logging.info("程序被用户中断")
    finally:
        stop_file_monitoring()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logging.info("程序退出")