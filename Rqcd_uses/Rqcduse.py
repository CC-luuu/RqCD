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



# 图片输入配置 - 3个文件夹结构
ROI_FOLDER = "roi_image"                    # ROI选择图片文件夹（1张图片）-
BACKGROUND_FOLDER = "background_images"     # 背景建模图片文件夹（5张图片）
DETECTION_FOLDER = "detection_image" # 检测图片文件夹（1张图片）
BIG_FOLDER = "big_result"        
ROI_CSV_FILE = "roi_coordinates.csv"        # ROI坐标CSV文件
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']  # 支持的图片格式
BACKGROUND_MODELING_IMAGES = 5              # 用于背景建模的图片数量

# 文件监控配置
BACKGROUND_CHECK_INTERVAL = 30  # 背景图片检查间隔（秒） - 半分钟
DETECTION_CHECK_INTERVAL = 1   # 检测图片检查间隔（秒） - 一分钟

# 全局变量用于文件监控
background_last_modified = None
detection_last_modified = None
monitoring_active = False
monitor_thread = None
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
                        'ROI1面积': int(row['ROI1面积']),
                        'ROI2面积': int(row['ROI2面积']),
                        'ROI3面积': int(row['ROI3面积'])
                    }
        except Exception as e:
            initialize_roi_time_csv(csv_filename)
            return
    
    # 更新当前时间段的数据
    data[time_id] = {
        'ROI1面积': int(roi1_area),
        'ROI2面积': int(roi2_area),
        'ROI3面积': int(roi3_area)
    }
    
    # 确保24时段的值等于0时段的值
    if time_id == 0:
        data[24] = data[0].copy()
    elif 24 in data and 0 in data:
        data[24] = data[0].copy()
    
    # 写入更新后的数据
    try:
        with open(csv_filename, 'w', newline='', encoding='utf-8') as file:
            fieldnames = ['TIME_ID', 'ROI1面积', 'ROI2面积', 'ROI3面积']
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            
            # 按时间ID顺序写入
            time_ids = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
            for tid in time_ids:
                if tid in data:
                    writer.writerow({
                        'TIME_ID': tid,
                        'ROI1面积': data[tid]['ROI1面积'],
                        'ROI2面积': data[tid]['ROI2面积'],
                        'ROI3面积': data[tid]['ROI3面积']
                    })
                else:
                    writer.writerow({
                        'TIME_ID': tid,
                        'ROI1面积': 0,
                        'ROI2面积': 0,
                        'ROI3面积': 0
                    })
        
    except Exception as e:
        pass

def initialize_roi_time_csv(csv_filename):
    """
    初始化roi_time.csv文件，所有面积值设为0
    仅在程序首次运行或新的一天开始时调用
    """
    try:
        with open(csv_filename, 'w', newline='', encoding='utf-8') as file:
            fieldnames = ['TIME_ID', 'ROI1面积', 'ROI2面积', 'ROI3面积']
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            
            # 写入所有时间段，初始面积为0
            time_ids = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]
            for time_id in time_ids:
                writer.writerow({
                    'TIME_ID': time_id,
                    'ROI1面积': 0,
                    'ROI2面积': 0,
                    'ROI3面积': 0
                })
        
    except Exception as e:
        pass



def big_result(valid_detections):
    """
    从检测到的变化区域中选取面积最大的区域，截取并保存到big_result文件夹
    
    Args:
        valid_detections: 检测到的有效变化区域列表，格式为 [(contour, zone, area), ...]
    """
    try:
        # 如果没有检测到变化区域，直接返回
        if not valid_detections:
            return False
        
        # 找到面积最大的变化区域
        max_area_detection = max(valid_detections, key=lambda x: x[2])  # x[2]是area
        max_contour, max_zone, max_area = max_area_detection
        
        # 获取最大区域的边界矩形坐标
        x, y, w, h = cv2.boundingRect(max_contour)
        
        # 读取result文件夹中的结果图片
        result_dir = "result"
        result_image_path = os.path.join(result_dir, "result.jpg")
        
        if not os.path.exists(result_image_path):
            return False
        
        # 读取结果图片
        result_image = cv2.imread(result_image_path)
        if result_image is None:
            return False
        
        # 确保截取区域在图片范围内
        img_height, img_width = result_image.shape[:2]
        x = max(0, x)
        y = max(0, y)
        x2 = min(img_width, x + w)
        y2 = min(img_height, y + h)
        
        # 截取最大变化区域
        cropped_region = result_image[y:y2, x:x2]
        
        # 确保big_result文件夹存在
        big_result_dir = BIG_FOLDER
        if not os.path.exists(big_result_dir):
            os.makedirs(big_result_dir)
        
        # 保存截取的图片，固定文件名为big_result.jpg
        big_result_path = os.path.join(big_result_dir, "big_result.jpg")
        success = cv2.imwrite(big_result_path, cropped_region)
        
        if success:
            return True
        else:
            return False
            
    except Exception as e:
        return False

def result_information(valid_detections, roi_regions):
    """
    记录每次检测的详细信息到result_information.csv文件中
    每次检测都会覆盖文件，只保留最新的检测结果
    
    参数:
    valid_detections: 检测到的有效变化区域列表，格式为 [(contour, zone, area), ...]
    roi_regions: ROI区域坐标列表
    """
    global roi1_area, roi2_area, roi3_area
    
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
                        four_points = f"({x},{y});({x+w},{y});({x+w},{y+h});({x},{y+h})"
                        roi_detections.append(four_points)
        
        # 将该ROI区域的所有变化区域坐标合并为一个字符串
        coordinates_str = "|".join(roi_detections) if roi_detections else "无检测"
        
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
        print(f"保存检测信息时出错: {e}")

def save_roi_areas_to_csv(roi1_area, roi2_area, roi3_area, csv_filename="roi_detection_results.csv"):
    """
    将ROI区域的入侵面积保存到CSV文件中
    每次检测都会覆盖文件，只保留最新的数据
    
    Args:
        roi1_area: ROI1区域的入侵面积
        roi2_area: ROI2区域的入侵面积  
        roi3_area: ROI3区域的入侵面积
        csv_filename: CSV文件名
    """
    try:
        # 准备数据行
        data_row = {
            'ROI1面积(px)': int(roi1_area),
            'ROI2面积(px)': int(roi2_area), 
            'ROI3面积(px)': int(roi3_area)
        }
        
        # 每次都重新创建文件，覆盖之前的内容
        with open(csv_filename, 'w', newline='', encoding='utf-8-sig') as csvfile:
            fieldnames = ['ROI1面积(px)', 'ROI2面积(px)', 'ROI3面积(px)']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            # 写入表头
            writer.writeheader()
            
            # 写入最新的数据行
            writer.writerow(data_row)
            
    except Exception as e:
        pass

def get_image_files(folder_path, silent=False):
    """获取文件夹中的所有图片文件，按文件名排序--X函数返回一个包含完整文件路径的字符串列表"""
    if not os.path.exists(folder_path):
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
        return []
    
    return image_files

def get_single_image(folder_path, expected_count=1, silent=False):
    """获取文件夹中的单张图片--X图片数量 = expected_count则返回第一张图片路径：if图片数量 ≠ expected_count-第一张图片路径-警告信息 + 使用首图的声明"""
    image_files = get_image_files(folder_path, silent=silent)
    if len(image_files) == 0:
        return None
    
    return image_files[0]

def load_roi_from_csv(csv_file_path):
    """
    从CSV文件加载ROI坐标
    CSV格式要求：
    ROI_ID,X,Y
    1,100,150
    1,200,150
    1,200,250
    1,100,250
    2,300,100
    2,400,100
    ...
    """
    try:
        if not os.path.exists(csv_file_path):
            return []
        
        df = pd.read_csv(csv_file_path)
        
        # 检查必要的列
        required_columns = ['ROI_ID', 'X', 'Y']
        if not all(col in df.columns for col in required_columns):
            return []
        
        roi_regions = []
        
        # 按ROI_ID分组
        for roi_id in sorted(df['ROI_ID'].unique()):
            roi_data = df[df['ROI_ID'] == roi_id]
            points = [(int(row['X']), int(row['Y'])) for _, row in roi_data.iterrows()]
            
            if len(points) >= 3:  # 至少需要3个点形成多边形
                roi_regions.append(points)
        
        return roi_regions
        
    except Exception as e:
        return []

def validate_folder_structure():
    """验证3个文件夹的结构是否正确"""
    
    # 验证ROI文件夹
    roi_image = get_single_image(ROI_FOLDER, 1)
    if roi_image is None:
        return False, None, None, None, None
    
    # 验证背景建模文件夹
    background_files = get_image_files(BACKGROUND_FOLDER)
    if len(background_files) == 0:
        return False, None, None, None, None
    
    # 验证检测文件夹
    detection_image = get_single_image(DETECTION_FOLDER, 1)
    if detection_image is None:
        return False, None, None, None, None
    
    # 验证并加载ROI坐标
    roi_regions = load_roi_from_csv(ROI_CSV_FILE)
    if not roi_regions:
        return False, None, None, None, None
    
    return True, roi_image, background_files, detection_image, roi_regions

def build_background_model(backSub, image_files, num_images=5):
    """
    使用前几张图片建立背景模型
    
    Args:
        backSub: MOG2背景减除器
        image_files: 图片文件列表
        num_images: 用于建模的图片数量
    """
    
    if len(image_files) < num_images:
        num_images = len(image_files)
    
    for i in range(num_images):
        frame = cv2.imread(image_files[i])
        if frame is None:
            continue
        
        # 应用背景减除器进行学习，学习率设为1.0进行快速学习
        _ = backSub.apply(frame, learningRate=0.25)

def get_file_modified_time(file_path):
    """获取文件的最新修改时间"""
    try:
        if os.path.exists(file_path):
            return os.path.getmtime(file_path)
        else:
            return None
    except Exception as e:
        return None

def get_first_image_in_folder(folder_path, silent=False):
    """获取文件夹中的第一张图片路径"""
    image_files = get_image_files(folder_path, silent=silent)
    if image_files:
        return image_files[0]
    return None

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
    
    # 获取最新的背景图片列表（静默模式，避免重复日志）
    background_files = get_image_files(BACKGROUND_FOLDER, silent=True)
    if not background_files:
        return False
    
    # 重新初始化背景减除器（重置背景模型）
    # 注意：MOG2没有clear方法，我们通过重新创建实现清除
    backSub.setBackgroundRatio(0.8)
    backSub.setNMixtures(3)
    
    # 使用新的图片重新建立背景模型
    build_background_model(backSub, background_files, len(background_files))
    
    return True

def perform_detection_with_current_model(backSub, roi_regions):
    """使用当前背景模型执行检测操作"""
    
    # 获取检测图片（静默模式，避免重复日志）
    detection_image = get_first_image_in_folder(DETECTION_FOLDER, silent=True)
    if not detection_image:
        return False
    
    # 读取检测图片
    frame = cv2.imread(detection_image)
    if frame is None:
        return False
    
    current_image_name = os.path.basename(detection_image)
    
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
        print("警告：没有设置ROI区域，使用全局检测")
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
            MIN_CONTOUR_AREA = 50  # 降低全局检测阈值
            if area > MIN_CONTOUR_AREA:
                valid_detections.append((contour, 0, area))
    
    # 绘制检测到的变化区域
    for contour, zone, area in valid_detections:
        # 获取轮廓的边界矩形
        x, y, w, h = cv2.boundingRect(contour)
        
        # 使用区域对应的颜色绘制检测框
        color = DEFAULT_PRECISION_CONFIG.region_colors[zone] if len(roi_regions) > 0 else (0, 255, 255)
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
        

    
    # 更新ROI区域面积
    if len(roi_regions) >= 3:
        update_roi_areas(valid_detections, roi_regions)
        # 保存ROI面积到CSV文件
        save_roi_areas_to_csv(roi1_area, roi2_area, roi3_area)
        # 记录详细的检测信息到result_information.csv
        result_information(valid_detections, roi_regions)
        # 只有检测到变化时才记录ROI时间段数据
        if valid_detections:
            roi_time(roi1_area, roi2_area, roi3_area)

    # 更新最新结果图片
    global latest_result_image
    latest_result_image = display_frame.copy()
    
    # 只有检测到变化时才保存到detected_changes文件夹
    # if valid_detections:
    #     # 创建当前检测的子文件夹
    #     timestamp = time.strftime("%Y%m%d_%H%M%S")
    #     output_dir = "detected_changes"
    #     if not os.path.exists(output_dir):
    #         os.makedirs(output_dir)
    #     
    #     # 检测到变化时保存
    #     detection_dir = os.path.join(output_dir, f"detection_{timestamp}")
    #     
    #     if not os.path.exists(detection_dir):
    #         os.makedirs(detection_dir)
    #     
    #     # 保存原始图片
    #     original_path = os.path.join(detection_dir, "original.jpg")
    #     cv2.imwrite(original_path, frame)
    #     
    #     # 保存标注后的图片
    #     marked_path = os.path.join(detection_dir, "detection_result.jpg")
    #     cv2.imwrite(marked_path, display_frame)
    #     
    #     # 保存前景掩码
    #     mask_path = os.path.join(detection_dir, "foreground_mask.jpg")
    #     cv2.imwrite(mask_path, fgMask)
    #     
    #     # 保存检测信息到文本文件
    #     info_path = os.path.join(detection_dir, "detection_info.txt")
    #     with open(info_path, "w", encoding="utf-8") as f:
    #         f.write(f"检测时间: {timestamp}\n")
    #         f.write(f"检测图片: {current_image_name}\n")
    #         f.write(f"检测到 {len(valid_detections)} 个变化区域\n\n")
    #         
    #         # 写入每个检测区域的详细信息
    #         for i, (contour, zone, area) in enumerate(valid_detections):
    #             x, y, w, h = cv2.boundingRect(contour)
    #             if len(roi_regions) > 0:
    #                 f.write(f"区域 #{i+1} - {DEFAULT_PRECISION_CONFIG.region_names[zone]}\n")
    #                 f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
    #             else:
    #                 f.write(f"区域 #{i+1} - 全局检测\n")
    #                 f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
        

    
    # 无论是否检测到变化，都更新result文件夹中的最新结果
    result_dir = "result"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    result_path = os.path.join(result_dir, "result.jpg")
    cv2.imwrite(result_path, display_frame)
    
    # 调用big_result函数处理最大变化区域
    if valid_detections:
        big_result(valid_detections)
    
    return True

def file_monitor_thread():
    """文件监控线程函数--X两个文件夹的图片修改时间"""
    global background_last_modified, detection_last_modified, monitoring_active
    global backSub_global, roi_regions_global
    
    background_check_counter = 0
    detection_check_counter = 0
    
    while monitoring_active:
        try:
            # 每秒检查一次，但根据计数器决定是否执行具体检查
            time.sleep(1)
            background_check_counter += 1
            detection_check_counter += 1
            
            # 检查背景图片（每30秒检查一次）
            if background_check_counter >= BACKGROUND_CHECK_INTERVAL:
                background_check_counter = 0
                
                background_image = get_first_image_in_folder(BACKGROUND_FOLDER, silent=True)
                if background_image:
                    current_modified = get_file_modified_time(background_image)
                    if current_modified and current_modified != background_last_modified:
                        
                        # 第二轮循环操作：更新ROI图片
                        draw_and_save_roi_image(roi_regions_global)
                        
                        if backSub_global and update_background_model(backSub_global):
                            background_last_modified = current_modified
            
            # 检查检测图片（每60秒检查一次）
            if detection_check_counter >= DETECTION_CHECK_INTERVAL:
                detection_check_counter = 0
                
                detection_image = get_first_image_in_folder(DETECTION_FOLDER, silent=True)
                if detection_image:
                    current_modified = get_file_modified_time(detection_image)
                    if current_modified and current_modified != detection_last_modified:
                        
                        if backSub_global and perform_detection_with_current_model(backSub_global, roi_regions_global):
                            detection_last_modified = current_modified
                    
        except Exception as e:
            continue

def start_file_monitoring():
    """启动文件监控"""
    global background_last_modified, detection_last_modified, monitoring_active, monitor_thread
    
    # 初始化文件修改时间（使用静默模式避免重复日志）
    background_image = get_first_image_in_folder(BACKGROUND_FOLDER, silent=True)
    detection_image = get_first_image_in_folder(DETECTION_FOLDER, silent=True)
    
    if background_image:
        background_last_modified = get_file_modified_time(background_image)
    else:
        background_last_modified = None
    
    if detection_image:
        detection_last_modified = get_file_modified_time(detection_image)
    else:
        detection_last_modified = None
    
    # 启动监控线程
    monitoring_active = True
    monitor_thread = threading.Thread(target=file_monitor_thread, daemon=True)
    monitor_thread.start()

def stop_file_monitoring():
    """停止文件监控"""
    global monitoring_active, monitor_thread
    
    if monitoring_active:
        monitoring_active = False
        if monitor_thread and monitor_thread.is_alive():
            monitor_thread.join(timeout=2)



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
        print("警告：colors参数为空，使用默认颜色")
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

def draw_precision_zone_lines(img, roi_regions, frame_height, config):
    """在ROI区域内绘制精度分区虚线"""
    if not roi_regions:
        return
    
    zone_height = frame_height // 4  # 整个图像高度的1/4
    
    # 为每个ROI区域绘制分区线
    for roi_points in roi_regions:
        if len(roi_points) < 3:
            continue
            
        # 创建ROI掩码
        mask = np.zeros((frame_height, img.shape[1]), dtype=np.uint8)
        points = np.array(roi_points, dtype=np.int32)
        cv2.fillPoly(mask, [points], 255)
        
        # 绘制三条分区线（分为4个区域）
        for i in range(1, 4):
            y_line = zone_height * i
            
            # 找到该水平线与ROI的交点
            line_mask = np.zeros_like(mask)
            cv2.line(line_mask, (0, y_line), (img.shape[1], y_line), 255, 1)
            
            # 获取交点 - 只在ROI区域内绘制虚线
            intersection = cv2.bitwise_and(mask, line_mask)
            contours, _ = cv2.findContours(intersection, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 在交点处绘制虚线
            for contour in contours:
                if len(contour) >= 2:
                    # 获取轮廓的最左和最右点
                    leftmost = tuple(contour[contour[:, :, 0].argmin()][0])
                    rightmost = tuple(contour[contour[:, :, 0].argmax()][0])
                    
                    # 绘制虚线
                    draw_dashed_line(img, leftmost, rightmost, config.region_colors[i-1], 1)
                    
                    # 在线的左端添加区域标签
                    label = f"{config.region_names[i-1]}"
                    cv2.putText(img, label, (leftmost[0] + 5, leftmost[1] - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, config.region_colors[i-1], 1)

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
    


def draw_and_save_roi_image(roi_regions):
    """
    在background_images文件夹的第一张图片上绘制ROI区域，并保存到roi_image文件夹
    """
    try:
        # 获取background_images文件夹的第一张图片
        background_image = get_first_image_in_folder(BACKGROUND_FOLDER, silent=True)
        if not background_image:
            print("错误：background_images文件夹为空，无法绘制ROI")
            return False
        
        # 读取背景图片
        frame = cv2.imread(background_image)
        if frame is None:
            print(f"错误：无法读取背景图片 {background_image}")
            return False
        
        # 创建副本用于绘制
        roi_frame = frame.copy()
        
        # 绘制ROI区域
        draw_roi_polygons(roi_frame, roi_regions)
        
        # 确保roi_image文件夹存在
        if not os.path.exists(ROI_FOLDER):
            os.makedirs(ROI_FOLDER)
        
        # 删除roi_image文件夹中的旧图片
        existing_images = get_image_files(ROI_FOLDER, silent=True)
        for old_image in existing_images:
            try:
                os.remove(old_image)
            except Exception as e:
                pass
        
        # 使用固定文件名保存ROI图片
        roi_image_filename = "roi_image.jpg"
        roi_image_path = os.path.join(ROI_FOLDER, roi_image_filename)
        
        # 保存新的ROI图片
        success = cv2.imwrite(roi_image_path, roi_frame)
        if success:
            return True
        else:
            return False
            
    except Exception as e:
        return False

def get_latest_detection_results():
    """
    获取最新的检测结果图片和ROI面积
    
    Returns:
        dict: 包含最新结果图片和ROI面积的字典
        {
            'image': numpy.ndarray,  # 最新的结果图片（已标注检测框的图片）
            'roi1_area': int,        # ROI1区域异物总面积（像素）
            'roi2_area': int,        # ROI2区域异物总面积（像素）
            'roi3_area': int,        # ROI3区域异物总面积（像素）
            'total_area': int,       # 所有ROI区域异物总面积
            'has_image': bool        # 是否有有效图片
        }
    """
    global latest_result_image, roi1_area, roi2_area, roi3_area
    
    return {
        'image': latest_result_image.copy() if latest_result_image is not None else None,
        'roi1_area': int(roi1_area),
        'roi2_area': int(roi2_area), 
        'roi3_area': int(roi3_area),
        'total_area': int(roi1_area + roi2_area + roi3_area),
        'has_image': latest_result_image is not None
    }

def main():
    global backSub_global, roi_regions_global  # 添加全局变量引用
    
    # 颜色定义（BGR格式）- 移到开头
    COLOR_CHANGE_BOX = (0, 255, 255)    # 黄色 - 画面变化框
    COLOR_ROI_BOX = (0, 255, 0)         # 绿色 - ROI区域框
    COLOR_TEXT_BG = (0, 0, 0)           # 黑色 - 文字背景
    COLOR_TEXT = (255, 255, 255)        # 白色 - 文字
    
    # 创建背景减除器（直接使用彩色图像的MOG2算法）
    print("初始化背景减除器...")
    backSub = cv2.createBackgroundSubtractorMOG2(history=50,varThreshold=130, detectShadows=False)
    
    backSub.setBackgroundRatio(0.8)  # 设置背景比率
    backSub.setNMixtures(2)          # 设置高斯混合数
    
    # 设置全局背景减除器引用
    backSub_global = backSub

    # 验证文件夹结构并获取图片路径和ROI坐标
    is_valid, roi_image_path, background_files, detection_image_path, roi_regions = validate_folder_structure()
    if not is_valid:
        return
    
    # 读取ROI图片获取尺寸信息
    first_frame = cv2.imread(roi_image_path)
    if first_frame is None:
        return
    
    # 获取图片的原始尺寸
    original_height, original_width = first_frame.shape[:2]
    
    # 保存ROI区域到全局变量
    roi_regions_global = roi_regions.copy()
    
    # 第一轮初始化：绘制ROI区域并保存到roi_image文件夹
    draw_and_save_roi_image(roi_regions)
    
    # 执行背景建模
    build_background_model(backSub, background_files, len(background_files))
    
    # 启动文件监控
    start_file_monitoring()
    
    # 创建保存图片的主目录
    # output_dir = "detected_changes"
    # if not os.path.exists(output_dir):
    #     os.makedirs(output_dir)
    
    # 读取检测图片
    frame = cv2.imread(detection_image_path)
    if frame is None:
        stop_file_monitoring()
        cv2.destroyAllWindows()
        return
    
    current_image_name = os.path.basename(detection_image_path)
    
    # 最小轮廓面积阈值（过滤掉太小的噪声）
    MIN_CONTOUR_AREA = 50  # 降低阈值，更容易检测到变化
    
    # 检测阶段 - 处理一次并显示结果
    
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
        
        for zone in range(4):
            # 创建当前区域的掩码
            # 防止除零错误
            if frame.shape[0] <= 0:
                break
            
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
        # 如果没有选择ROI，使用全局检测（原有逻辑）
        fgMask = backSub.apply(frame, learningRate=0.01)
        _, fgMask = cv2.threshold(fgMask, 200, 255, cv2.THRESH_BINARY)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4, 4))
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)
        
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (10, 10))
        fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_CLOSE, kernel_close)
        
        contours, _ = cv2.findContours(fgMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 使用精度配置处理检测结果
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
            MIN_CONTOUR_AREA = 50  # 降低全局检测阈值
            if area > MIN_CONTOUR_AREA:
                valid_detections.append((contour, 0, area))
    
    # 绘制检测到的变化区域
    for contour, zone, area in valid_detections:
        # 获取轮廓的边界矩形
        x, y, w, h = cv2.boundingRect(contour)
        
        # 使用区域对应的颜色绘制检测框
        color = DEFAULT_PRECISION_CONFIG.region_colors[zone] if len(roi_regions) > 0 else COLOR_CHANGE_BOX
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
        

    
    # 更新ROI区域面积
    if len(roi_regions) >= 3:
        update_roi_areas(valid_detections, roi_regions)
        # 保存ROI面积到CSV文件
        save_roi_areas_to_csv(roi1_area, roi2_area, roi3_area)
        # 记录详细的检测信息到result_information.csv
        result_information(valid_detections, roi_regions)
        # 只有检测到变化时才记录ROI时间段数据
        if valid_detections:
            roi_time(roi1_area, roi2_area, roi3_area)
    # 更新最新结果图片
    global latest_result_image
    latest_result_image = display_frame.copy()
    
    # 调用big_result函数处理最大变化区域
    big_result(valid_detections)
    
    # 只有检测到变化时才保存到detected_changes文件夹
    # if valid_detections:
    #     # 创建当前检测的子文件夹
    #     timestamp = time.strftime("%Y%m%d_%H%M%S")
    #     output_dir = "detected_changes"
    #     if not os.path.exists(output_dir):
    #         os.makedirs(output_dir)
    #     
    #     # 检测到变化时保存
    #     detection_dir = os.path.join(output_dir, f"detection_{timestamp}")
    #     
    #     if not os.path.exists(detection_dir):
    #         os.makedirs(detection_dir)
    #     
    #     # 保存原始图片
    #     original_path = os.path.join(detection_dir, "original.jpg")
    #     cv2.imwrite(original_path, frame)
    #     
    #     # 保存标注后的图片
    #     marked_path = os.path.join(detection_dir, "detection_result.jpg")
    #     cv2.imwrite(marked_path, display_frame)
    #     
    #     # 保存前景掩码
    #     mask_path = os.path.join(detection_dir, "foreground_mask.jpg")
    #     cv2.imwrite(mask_path, fgMask)
    #     
    #     # 保存检测信息到文本文件
    #     info_path = os.path.join(detection_dir, "detection_info.txt")
    #     with open(info_path, "w", encoding="utf-8") as f:
    #         f.write(f"检测时间: {timestamp}\n")
    #         f.write(f"检测图片: {current_image_name}\n")
    #         f.write(f"检测到 {len(valid_detections)} 个变化区域\n\n")
    #         
    #         # 写入每个检测区域的详细信息
    #         for i, (contour, zone, area) in enumerate(valid_detections):
    #             x, y, w, h = cv2.boundingRect(contour)
    #             if len(roi_regions) > 0:
    #                 f.write(f"区域 #{i+1} - {DEFAULT_PRECISION_CONFIG.region_names[zone]}\n")
    #                 f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
    #             else:
    #                 f.write(f"区域 #{i+1} - 全局检测\n")
    #                 f.write(f"位置: ({x}, {y}), 大小: {w}x{h}, 面积: {int(area)}px\n\n")
        

    
    # 无论是否检测到变化，都更新result文件夹中的最新结果
    result_dir = "result"
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)
    result_path = os.path.join(result_dir, "result.jpg")
    cv2.imwrite(result_path, display_frame)
    
    # 绘制精度分区线
    if len(roi_regions) > 0:
        draw_precision_zone_lines(display_frame, roi_regions, original_height, DEFAULT_PRECISION_CONFIG)
    
    # 停止文件监控
    # stop_file_monitoring()  # 注释掉这行
    
    # 添加主循环保持程序运行
    try:
        while True:
            time.sleep(0.8)  # 每秒检查一次
            # 文件监控线程会在后台自动处理文件变化
    except KeyboardInterrupt:
        print("程序被用户中断")
    finally:
        stop_file_monitoring()

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("程序退出")