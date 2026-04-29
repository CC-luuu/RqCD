import cv2
import numpy as np
import os
import glob
import time
import threading
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple
import csv
from datetime import datetime
import logging  # 导入logging模块

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='/home/pi/rqsp.log'  # 日志文件路径
)

# 图片输入配置 - 2个文件夹结构
BACKGROUND_FOLDER = "background_images"     # 背景建模图片文件夹（5张图片）
DETECTION_FOLDER = "detection_image"       # 检测图片文件夹（1张图片）
ROI_CSV_FILE = "roi_coordinates.csv"        # ROI坐标CSV文件
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']  # 支持的图片格式
BACKGROUND_MODELING_IMAGES = 5              # 用于背景建模的图片数量

# 文件监控配置
BACKGROUND_CHECK_INTERVAL = 30  # 背景图片检查间隔（秒） - 半分钟
DETECTION_CHECK_INTERVAL = 1   # 检测图片检查间隔（秒） - 一分钟

# 全局变量用于文件监控
background_last_modified = None  # 记录背景图片文件夹中最新一张图片的最后修改时间-用于判断背景图片是否被更新
detection_last_modified = None  # 同上-图片文件夹
monitoring_active = False      # 文件监控线程的运行状态标志  bool： True - 监控线程正在运行 False - 监控线程已停止或未启动。作用: 控制监控线程的生命周期
monitor_thread = None          # 文件监控线程的实例引用  存储监控线程对象 用于在程序退出时安全停止线程 类型: threading.Thread 或 None
backSub_global = None          # 全局背景减除器
roi_regions_global = []        # 全局ROI区域

# 记录三个ROI区域的异物总面积
roi1_area = 0
roi2_area = 0
roi3_area = 0


def get_image_files(folder_path, silent=False):
    """获取文件夹中的所有图片文件，按文件名排序--X函数返回一个包含完整文件路径的字符串列表"""
    if not os.path.exists(folder_path):
        if not silent:
            logging.error(f"图片文件夹 '{folder_path}' 不存在")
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
            logging.error(f"在文件夹 '{folder_path}' 中没有找到支持的图片文件")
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

def get_single_image(folder_path, expected_count=1, silent=False):
    """获取文件夹中的单张图片--X图片数量 = expected_count则返回第一张图片路径：if图片数量 ≠ expected_count-第一张图片路径-警告信息 + 使用首图的声明"""
    image_files = get_image_files(folder_path, silent=silent)
    if len(image_files) == 0:
        return None
    elif len(image_files) != expected_count:
        if not silent:
            logging.warning(f"文件夹 '{folder_path}' 中有 {len(image_files)} 张图片，期望 {expected_count} 张")
            logging.warning(f"将使用第一张图片: {os.path.basename(image_files[0])}")
    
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
            logging.error(f"ROI坐标文件 '{csv_file_path}' 不存在")
            return []
        
        df = pd.read_csv(csv_file_path)
        
        # 检查必要的列
        required_columns = ['ROI_ID', 'X', 'Y']
        if not all(col in df.columns for col in required_columns):
            logging.error(f"CSV文件缺少必要的列。需要：{required_columns}")
            logging.error(f"实际列：{list(df.columns)}")
            return []
        
        roi_regions = []
        
        # 按ROI_ID分组
        for roi_id in sorted(df['ROI_ID'].unique()):
            roi_data = df[df['ROI_ID'] == roi_id]
            points = [(int(row['X']), int(row['Y'])) for _, row in roi_data.iterrows()]
            
            if len(points) >= 3:  # 至少需要3个点形成多边形
                roi_regions.append(points)
                logging.info(f"加载ROI区域 {roi_id}：{len(points)} 个坐标点")
            else:
                logging.warning(f"ROI区域 {roi_id} 只有 {len(points)} 个点，需要至少3个点")
        
        logging.info(f"成功从CSV文件加载 {len(roi_regions)} 个ROI区域")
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
        logging.error(f"背景建模文件夹 '{BACKGROUND_FOLDER}' 中没有图片")
        return False, None, None, None
    elif len(background_files) < BACKGROUND_MODELING_IMAGES:
        logging.warning(f"背景建模文件夹中只有 {len(background_files)} 张图片，期望 {BACKGROUND_MODELING_IMAGES} 张")
        logging.warning("将使用所有可用图片进行背景建模")
    
    # 验证检测文件夹
    detection_image = get_single_image(DETECTION_FOLDER, 1)
    if detection_image is None:
        logging.error(f"检测文件夹 '{DETECTION_FOLDER}' 中没有图片")
        return False, None, None, None
    
    # 验证并加载ROI坐标
    roi_regions = load_roi_from_csv(ROI_CSV_FILE)
    if not roi_regions:
        logging.error(f"无法从 '{ROI_CSV_FILE}' 加载ROI坐标")
        return False, None, None, None
    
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
        logging.warning(f"图片数量不足，仅有 {len(image_files)} 张图片")
        num_images = len(image_files)
    
    for i in range(num_images):
        frame = cv2.imread(image_files[i])
        if frame is None:
            logging.warning(f"无法读取图片 {image_files[i]}")
            continue
        
        # 应用背景减除器进行学习，学习率设为1.0进行快速学习
        _ = backSub.apply(frame, learningRate=0.25)
        
        logging.info(f"背景建模进度: {i+1}/{num_images} - {os.path.basename(image_files[i])}")
    
    logging.info("=== 背景建模完成 ===\n")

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
        logging.error("背景图片文件夹为空，无法更新背景建模")
        return False
    
    # 重新初始化背景减除器（重置背景模型）
    # 注意：MOG2没有clear方法，我们通过重新创建实现清除
    backSub.setBackgroundRatio(0.8)
    backSub.setNMixtures(3)
    
    # 使用新的图片重新建立背景模型
    build_background_model(backSub, background_files, len(background_files))
    
    logging.info("=== 背景建模更新完成 ===\n")
    return True

def perform_detection_with_current_model(backSub, roi_regions):
    """使用当前背景模型执行检测操作"""
    logging.info(f"\n=== 检测到检测图片变化，开始执行检测 ===")
    
    # 获取检测图片（静默模式，避免重复日志）
    detection_image = get_first_image_in_folder(DETECTION_FOLDER, silent=True)
    if not detection_image:
        logging.error("检测图片文件夹为空，无法执行检测")
        return False
    
    # 读取检测图片
    frame = cv2.imread(detection_image)
    if frame is None:
        logging.error(f"无法读取检测图片 {detection_image}")
        return False
    
    current_image_name = os.path.basename(detection_image)
    logging.info(f"开始检测图片: {current_image_name}")
    
    # 创建用于显示的彩色图像副本（注：虽然创建了但移除了显示相关代码）
    display_frame = frame.copy()
    
    # 绘制ROI区域（注：保留绘制逻辑但移除了显示相关代码）
  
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
        logging.warning("没有设置ROI区域，使用全局检测")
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
    
    # 绘制检测到的变化区域（注：保留绘制逻辑但移除了显示相关代码）
    for contour, zone, area in valid_detections:
        # 获取轮廓的边界矩形
        x, y, w, h = cv2.boundingRect(contour)
        
        # 使用区域对应的颜色绘制检测框
        color = DEFAULT_PRECISION_CONFIG.region_colors[zone] if len(roi_regions) > 0 else (0, 255, 255)
        cv2.rectangle(display_frame, (x, y), (x + w, y + h), color, 2)
        
        
        # 控制台输出检测信息（已替换为logging）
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
        # 记录检测信息到CSV文件
        result_information(valid_detections, roi_regions)

    
    logging.info("=== 自动检测完成 ===\n")
    return True

def file_monitor_thread():
    """文件监控线程函数--X两个文件夹的图片修改时间"""
    global background_last_modified, detection_last_modified, monitoring_active
    global backSub_global, roi_regions_global
    
    logging.info("=== 文件监控线程启动 ===")
    logging.info(f"背景图片检查间隔: {BACKGROUND_CHECK_INTERVAL} 秒")
    logging.info(f"检测图片检查间隔: {DETECTION_CHECK_INTERVAL} 秒")
    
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
                        logging.info(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 检测到背景图片变化")
                        
                        if backSub_global and update_background_model(backSub_global):
                            background_last_modified = current_modified
                            logging.info(f"背景建模更新成功，新的修改时间: {time.ctime(current_modified)}")
                        else:
                            logging.error("背景建模更新失败")
                # else:
                #     print("警告：背景图片文件夹为空")  # 静默模式下不打印警告
            
            # 检查检测图片（每60秒检查一次）
            if detection_check_counter >= DETECTION_CHECK_INTERVAL:
                detection_check_counter = 0
                
                detection_image = get_first_image_in_folder(DETECTION_FOLDER, silent=True)
                if detection_image:
                    current_modified = get_file_modified_time(detection_image)
                    if current_modified and current_modified != detection_last_modified:
                        logging.info(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] 检测到检测图片变化")
                        
                        if backSub_global and perform_detection_with_current_model(backSub_global, roi_regions_global):
                            detection_last_modified = current_modified
                            logging.info(f"自动检测完成，新的修改时间: {time.ctime(current_modified)}")
                        else:
                            logging.error("自动检测失败")
                # else:
                #     print("警告：检测图片文件夹为空")  # 静默模式下不打印警告
                    
        except Exception as e:
            logging.error(f"文件监控线程错误: {e}")
            continue
    
    logging.info("=== 文件监控线程结束 ===")

def start_file_monitoring():
    """启动文件监控"""
    global background_last_modified, detection_last_modified, monitoring_active, monitor_thread
    
    # 初始化文件修改时间（使用静默模式避免重复日志）
    background_image = get_first_image_in_folder(BACKGROUND_FOLDER, silent=True)
    detection_image = get_first_image_in_folder(DETECTION_FOLDER, silent=True)
    
    if background_image:
        background_last_modified = get_file_modified_time(background_image)
        logging.info(f"初始背景图片修改时间: {time.ctime(background_last_modified) if background_last_modified else 'Unknown'}")
    else:
        logging.warning("背景图片文件夹为空")
        background_last_modified = None
    
    if detection_image:
        detection_last_modified = get_file_modified_time(detection_image)
        logging.info(f"初始检测图片修改时间: {time.ctime(detection_last_modified) if detection_last_modified else 'Unknown'}")
    else:
        logging.warning("检测图片文件夹为空")
        detection_last_modified = None
    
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



#根据当前点的纵坐标和图像的整体高度来确定当前区域属于哪个精度范围
def get_precision_zone(y_coord, frame_height, total_zones=4):
    """根据Y坐标确定精度区域（0-3，从上到下）"""
    zone_height = frame_height // total_zones
    zone = min(y_coord // zone_height, total_zones - 1)
    return int(zone)

def get_highest_precision_zone(contour, frame_height):
    """获取轮廓跨越的最高精度区域（精度最高的区域）-X当轮廓跨区域时应该选取的精度选择"""
    # 获取轮廓的边界框
    x, y, w, h = cv2.boundingRect(contour)
    
    # 计算轮廓跨越的所有区域
    top_zone = get_precision_zone(y, frame_height)
    bottom_zone = get_precision_zone(y + h - 1, frame_height)
    
    # 返回精度最高的区域（数字越大精度越高）
    return max(top_zone, bottom_zone)

def process_contour_with_precision(contour, frame_height, config):
    """根据轮廓所在区域的精度配置处理轮廓--删除不符合大小的变化区域"""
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



def result_information(valid_detections, roi_regions):
    """
    -x面积和坐标信息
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




def main():
    global backSub_global, roi_regions_global  # 添加全局变量引用
    
    # 颜色定义（BGR格式）- 移到开头
    COLOR_CHANGE_BOX = (0, 255, 255)    # 黄色 - 画面变化框
    
    # 创建MOG2背景减除器
    backSub = cv2.createBackgroundSubtractorMOG2(detectShadows=True)
    
    backSub.setBackgroundRatio(0.8)  # 设置背景比率
    backSub.setNMixtures(2)          # 设置高斯混合数
    
    # 设置全局背景减除器引用
    backSub_global = backSub

    # 循环验证文件夹结构，直到验证成功
    logging.info("开始验证文件夹结构...")
    while True:
        is_valid, background_files, detection_image_path, roi_regions = validate_folder_structure()
        if is_valid:
            logging.info("文件夹结构验证成功，继续执行程序...")
            break
        else:
            logging.info("文件夹结构验证失败，等待0.5秒后重新检测...")
            time.sleep(0.5)  # 等待3秒后重新检测
    
    # 读取检测图片获取尺寸信息
    first_frame = cv2.imread(detection_image_path)
    if first_frame is None:
        logging.error(f"无法读取检测图片 {detection_image_path}")
        return
    
    # 获取图片的原始尺寸
    original_height, original_width = first_frame.shape[:2]
    
    logging.info(f"图片原始分辨率: {original_width} x {original_height}")
    logging.info(f"成功加载 {len(roi_regions)} 个ROI区域")
    logging.info(f"背景建模将使用: {len(background_files)} 张图片")
    logging.info(f"检测图片: {os.path.basename(detection_image_path)}")
    
    # 检查ROI区域数量
    if len(roi_regions) < max_roi_count:
        logging.warning(f"ROI区域数量不足，期望 {max_roi_count} 个，实际 {len(roi_regions)} 个")
    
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
    logging.info("程序在后台运行中...")
    logging.info("=======================")
    
    # 创建保存图片的主目录
    # output_dir = "detected_changes"
    # if not os.path.exists(output_dir):
    #     os.makedirs(output_dir)
    
    # 读取检测图片
    frame = cv2.imread(detection_image_path)
    if frame is None:
        logging.error(f"无法读取检测图片 {detection_image_path}")
        stop_file_monitoring()
        cv2.destroyAllWindows()  # 保留资源释放代码
        return
    
    current_image_name = os.path.basename(detection_image_path)
    logging.info(f"开始检测图片: {current_image_name}")
    
    # 最小轮廓面积阈值（过滤掉太小的噪声）
    MIN_CONTOUR_AREA = 50  # 降低阈值，更容易检测到变化
    
    # 检测阶段 - 处理一次并显示结果
    logging.info("正在处理检测图片...")
    
    # 创建用于显示的彩色图像副本（注：虽然创建了但移除了显示相关代码）
    display_frame = frame.copy()
    
    # 绘制ROI区域（注：保留绘制逻辑但移除了显示相关代码）
    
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
                logging.warning(f"图片高度无效 ({frame.shape[0]})，跳过分区处理")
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
    
    # 绘制检测到的变化区域（注：保留绘制逻辑但移除了显示相关代码）
    for contour, zone, area in valid_detections:
        # 获取轮廓的边界矩形
        x, y, w, h = cv2.boundingRect(contour)
        
        # 使用区域对应的颜色绘制检测框
        color = DEFAULT_PRECISION_CONFIG.region_colors[zone] if len(roi_regions) > 0 else COLOR_CHANGE_BOX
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
    
    # 更新ROI区域面积
    if len(roi_regions) >= 3:
        update_roi_areas(valid_detections, roi_regions)
        # 记录检测信息到CSV文件
        result_information(valid_detections, roi_regions)
    
    
    # 绘制精度分区线（注：保留逻辑但移除了显示相关代码）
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
        cv2.destroyAllWindows()  # 保留资源释放代码

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logging.critical(f"程序异常退出: {e}")
        raise
    except KeyboardInterrupt:
        logging.info("程序被用户终止")