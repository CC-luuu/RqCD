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

# 配置日志系统
logger = logging.getLogger()
logger.setLevel(logging.INFO)

file_handler = TimedRotatingFileHandler(
    filename='rqdc.log',
    when='midnight',
    interval=1,
    backupCount=30,
    encoding='utf-8',
    delay=False
)

formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)

# 系统配置参数
BACKGROUND_FOLDER = "background_images"
DETECTION_FOLDER = "detection_image"
ROI_CSV_FILE = "roi_coordinates.csv"
IMAGE_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
BACKGROUND_MODELING_IMAGES = 5
BACKGROUND_CHECK_INTERVAL = 1
DETECTION_CHECK_INTERVAL = 0.2
ROI_CHECK_INTERVAL = 30
RESOLUTION_SCALE = 0.5

# 全局变量
background_last_modified = None
detection_last_modified = None
image_num_last_modified = None
roi_last_modified = None
monitoring_active = False
monitor_thread = None
backSub_global = None
roi_regions_global = []
current_image_num = None

class DetectionSystem:
    def __init__(self):
        self.setup_background_subtractor()
        
    def setup_background_subtractor(self):
        """初始化背景减除器"""
        global backSub_global
        backSub_global = cv2.createBackgroundSubtractorMOG2(
            history=50, 
            varThreshold=200, 
            detectShadows=False
        )
        backSub_global.setBackgroundRatio(0.8)
        backSub_global.setNMixtures(3)
        logging.info("背景减除器初始化完成")
    
    def get_image_files(self, folder_path, silent=False):
        """获取文件夹中的所有图片文件"""
        if not os.path.exists(folder_path):
            if not silent:
                logging.error(f"错误：图片文件夹 '{folder_path}' 不存在")
            return []
        
        image_files = []
        for ext in IMAGE_EXTENSIONS:
            pattern = os.path.join(folder_path, f"*{ext}")
            image_files.extend(glob.glob(pattern))
            pattern = os.path.join(folder_path, f"*{ext.upper()}")
            image_files.extend(glob.glob(pattern))
        
        image_files = list(set(image_files))
        image_files.sort()
        
        if not image_files and not silent:
            logging.error(f"错误：在文件夹 '{folder_path}' 中没有找到支持的图片文件")
        
        return image_files
    
    def load_roi_from_csv(self, csv_file_path):
        """从CSV文件加载ROI坐标"""
        try:
            if not os.path.exists(csv_file_path):
                logging.error(f"错误：ROI坐标文件 '{csv_file_path}' 不存在")
                return []
            
            df = pd.read_csv(csv_file_path)
            required_columns = ['ROI_ID', 'X', 'Y']
            if not all(col in df.columns for col in required_columns):
                logging.error(f"错误：CSV文件缺少必要的列。需要：{required_columns}")
                return []
            
            roi_regions = []
            for roi_id in sorted(df['ROI_ID'].unique()):
                roi_data = df[df['ROI_ID'] == roi_id]
                points = [(int(row['X'] / RESOLUTION_SCALE), int(row['Y'] / RESOLUTION_SCALE)) 
                         for _, row in roi_data.iterrows()]
                
                if len(points) >= 3:
                    roi_regions.append(points)
                    logging.info(f"加载ROI区域 {roi_id}：{len(points)} 个坐标点")
            
            logging.info(f"成功从CSV文件加载 {len(roi_regions)} 个ROI区域")
            return roi_regions
            
        except Exception as e:
            logging.error(f"读取ROI坐标文件失败: {e}")
            return []
    
    def build_background_model(self, image_files):
        """建立背景模型"""
        global backSub_global
        logging.info(f"开始背景建模：使用 {len(image_files)} 张图片")
        
        num_images = min(len(image_files), BACKGROUND_MODELING_IMAGES)
        
        for i in range(num_images):
            frame = cv2.imread(image_files[i])
            if frame is None:
                logging.warning(f"警告：无法读取图片 {image_files[i]}")
                continue
            
            # 降分辨率处理
            frame = cv2.resize(frame, None, fx=RESOLUTION_SCALE, fy=RESOLUTION_SCALE)
            _ = backSub_global.apply(frame, learningRate=0.25)
            logging.info(f"背景建模进度: {i+1}/{num_images} - {os.path.basename(image_files[i])}")
        
        # 保存背景模型
        try:
            background_image = backSub_global.getBackgroundImage()
            if background_image is not None:
                save_dir = "background_model_results"
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                
                save_path = f"{save_dir}/background_model.jpg"
                cv2.imwrite(save_path, background_image)
                logging.info(f"背景模型图像已保存到: {save_path}")
        except Exception as e:
            logging.error(f"保存背景模型图像失败: {e}")
        
        logging.info("背景建模完成")
    
    def read_image_num_from_file(self):
        """从image_num.txt文件读取图片编号"""
        try:
            image_num_file = os.path.join(DETECTION_FOLDER, "image_num.txt")
            if os.path.exists(image_num_file):
                with open(image_num_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content.isdigit():
                        return int(content)
            return None
        except Exception as e:
            logging.error(f"读取image_num.txt失败: {e}")
            return None
    
    def write_image_num_low_file(self, image_num):
        """写入处理完成标记到image_num_low.txt"""
        try:
            image_num_low_file = os.path.join(DETECTION_FOLDER, "image_num_low.txt")
            with open(image_num_low_file, 'w', encoding='utf-8') as f:
                f.write(str(image_num))
            logging.info(f"已写入处理完成标记: {image_num}")
        except Exception as e:
            logging.error(f"写入image_num_low.txt失败: {e}")
    
    def perform_detection(self, image_num, roi_regions):
        """执行异物检测"""
        try:
            # 读取检测图片
            detection_image_path = os.path.join(DETECTION_FOLDER, f"detection_image{image_num}.jpg")
            if not os.path.exists(detection_image_path):
                logging.error(f"检测图片不存在: {detection_image_path}")
                return False
            
            frame = cv2.imread(detection_image_path)
            if frame is None:
                logging.error(f"无法读取检测图片: {detection_image_path}")
                return False
            
            # 降分辨率处理
            frame_resized = cv2.resize(frame, None, fx=RESOLUTION_SCALE, fy=RESOLUTION_SCALE)
            
            # 保存降分辨率图片
            low_res_path = os.path.join(DETECTION_FOLDER, f"detection_image_low{image_num}.jpg")
            cv2.imwrite(low_res_path, frame_resized)
            logging.info(f"降分辨率图片已保存: {low_res_path}")
            
            # 背景减除
            fgMask = backSub_global.apply(frame_resized, learningRate=0)
            
            # 形态学操作
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_OPEN, kernel)
            fgMask = cv2.morphologyEx(fgMask, cv2.MORPH_CLOSE, kernel)
            
            # 查找轮廓
            contours, _ = cv2.findContours(fgMask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # 创建结果图像
            result_image = frame_resized.copy()
            
            # 检测结果数据
            detection_results = []
            current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # 处理每个ROI区域
            for roi_idx, roi_points in enumerate(roi_regions):
                roi_mask = np.zeros(frame_resized.shape[:2], dtype=np.uint8)
                cv2.fillPoly(roi_mask, [np.array(roi_points, dtype=np.int32)], 255)
                
                # 绘制ROI区域
                cv2.polylines(result_image, [np.array(roi_points, dtype=np.int32)], 
                             True, (0, 255, 0), 2)
                cv2.putText(result_image, f'ROI{roi_idx+1}', 
                           tuple(roi_points[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                # 计算ROI区域内的异物面积
                roi_foreground = cv2.bitwise_and(fgMask, roi_mask)
                roi_area = cv2.countNonZero(roi_foreground)
                
                # 查找ROI区域内的轮廓
                roi_contours = []
                contour_coords = []
                
                for contour in contours:
                    # 检查轮廓是否在ROI区域内
                    contour_mask = np.zeros(frame_resized.shape[:2], dtype=np.uint8)
                    cv2.fillPoly(contour_mask, [contour], 255)
                    intersection = cv2.bitwise_and(contour_mask, roi_mask)
                    
                    if cv2.countNonZero(intersection) > 0:
                        roi_contours.append(contour)
                        # 获取轮廓边界框坐标
                        x, y, w, h = cv2.boundingRect(contour)
                        contour_coords.append(f"({x},{y});({x+w},{y});({x+w},{y+h});({x},{y+h})")
                        
                        # 绘制轮廓
                        cv2.drawContours(result_image, [contour], -1, (0, 0, 255), 2)
                
                # 保存检测结果
                coords_str = "|".join(contour_coords) if contour_coords else ""
                detection_results.append({
                    'ROI区域': f'ROI{roi_idx+1}',
                    '检测时间': current_time,
                    '检测总面积': roi_area,
                    '变化区域坐标': coords_str
                })
                
                logging.info(f"ROI{roi_idx+1} 检测面积: {roi_area} 像素")
            
            # 保存检测结果CSV
            result_csv_path = f"result_information{image_num}.csv"
            df_results = pd.DataFrame(detection_results)
            df_results.to_csv(result_csv_path, index=False, encoding='utf-8-sig')
            logging.info(f"检测结果已保存: {result_csv_path}")
            
            # 保存结果图像
            result_dir = f"result{image_num}"
            if not os.path.exists(result_dir):
                os.makedirs(result_dir)
            
            result_image_path = os.path.join(result_dir, f"result{image_num}.jpg")
            cv2.imwrite(result_image_path, result_image)
            logging.info(f"结果图像已保存: {result_image_path}")
            
            return True
            
        except Exception as e:
            logging.error(f"检测过程出错: {e}")
            return False
    
    def get_file_modified_time(self, file_path):
        """获取文件修改时间"""
        try:
            if os.path.exists(file_path):
                return os.path.getmtime(file_path)
            return None
        except Exception as e:
            logging.error(f"获取文件修改时间失败: {e}")
            return None
    
    def file_monitor_thread(self):
        """文件监控线程"""
        global background_last_modified, detection_last_modified, image_num_last_modified
        global roi_last_modified, monitoring_active, current_image_num
        
        logging.info("文件监控线程启动")
        
        while monitoring_active:
            try:
                # 监控背景图片文件夹
                background_files = self.get_image_files(BACKGROUND_FOLDER, silent=True)
                if background_files:
                    latest_bg_time = max([self.get_file_modified_time(f) for f in background_files])
                    if background_last_modified is None:
                        background_last_modified = latest_bg_time
                    elif latest_bg_time > background_last_modified:
                        logging.info("检测到背景图片变化，重新建立背景模型")
                        self.setup_background_subtractor()
                        self.build_background_model(background_files)
                        background_last_modified = latest_bg_time
                
                # 监控image_num.txt文件
                image_num_file = os.path.join(DETECTION_FOLDER, "image_num.txt")
                current_time = self.get_file_modified_time(image_num_file)
                
                if image_num_last_modified is None:
                    image_num_last_modified = current_time
                    current_image_num = self.read_image_num_from_file()
                elif current_time and current_time > image_num_last_modified:
                    logging.info("检测到image_num.txt文件变化")
                    new_image_num = self.read_image_num_from_file()
                    
                    if new_image_num is not None and new_image_num != current_image_num:
                        logging.info(f"开始处理图片编号: {new_image_num}")
                        
                        # 执行检测
                        if self.perform_detection(new_image_num, roi_regions_global):
                            # 写入处理完成标记
                            self.write_image_num_low_file(new_image_num)
                            current_image_num = new_image_num
                            logging.info(f"图片 {new_image_num} 处理完成")
                        else:
                            logging.error(f"图片 {new_image_num} 处理失败")
                    
                    image_num_last_modified = current_time
                
                # 监控ROI坐标文件
                roi_time = self.get_file_modified_time(ROI_CSV_FILE)
                if roi_last_modified is None:
                    roi_last_modified = roi_time
                elif roi_time and roi_time > roi_last_modified:
                    logging.info("检测到ROI坐标文件变化，重新加载")
                    roi_regions_global.clear()
                    roi_regions_global.extend(self.load_roi_from_csv(ROI_CSV_FILE))
                    roi_last_modified = roi_time
                
                time.sleep(DETECTION_CHECK_INTERVAL)
                
            except Exception as e:
                logging.error(f"文件监控线程出错: {e}")
                time.sleep(1)
        
        logging.info("文件监控线程结束")
    
    def start_file_monitoring(self):
        """启动文件监控"""
        global monitoring_active, monitor_thread, roi_regions_global
        
        if monitoring_active:
            logging.warning("文件监控已在运行中")
            return
        
        # 初始化ROI区域
        roi_regions_global.extend(self.load_roi_from_csv(ROI_CSV_FILE))
        
        # 初始化背景模型
        background_files = self.get_image_files(BACKGROUND_FOLDER)
        if background_files:
            self.build_background_model(background_files)
        
        # 启动监控线程
        monitoring_active = True
        monitor_thread = threading.Thread(target=self.file_monitor_thread, daemon=True)
        monitor_thread.start()
        
        logging.info("文件监控已启动")
    
    def stop_file_monitoring(self):
        """停止文件监控"""
        global monitoring_active, monitor_thread
        
        if not monitoring_active:
            logging.warning("文件监控未在运行")
            return
        
        monitoring_active = False
        if monitor_thread:
            monitor_thread.join(timeout=5)
        
        logging.info("文件监控已停止")
    
    def validate_folder_structure(self):
        """验证文件夹结构"""
        logging.info("验证文件夹结构")
        
        # 验证背景建模文件夹
        background_files = self.get_image_files(BACKGROUND_FOLDER)
        if len(background_files) == 0:
            logging.error(f"错误：背景建模文件夹 '{BACKGROUND_FOLDER}' 中没有图片")
            return False
        
        # 验证检测文件夹
        if not os.path.exists(DETECTION_FOLDER):
            logging.error(f"错误：检测文件夹 '{DETECTION_FOLDER}' 不存在")
            return False
        
        # 验证ROI坐标文件
        if not os.path.exists(ROI_CSV_FILE):
            logging.warning(f"警告：ROI坐标文件 '{ROI_CSV_FILE}' 不存在")
        
        logging.info("文件夹结构验证成功")
        return True

def main():
    """主函数"""
    logging.info("异物入侵检测系统启动")
    
    # 创建检测系统实例
    detection_system = DetectionSystem()
    
    # 验证文件夹结构
    if not detection_system.validate_folder_structure():
        logging.error("文件夹结构验证失败，程序退出")
        return
    
    try:
        # 启动文件监控
        detection_system.start_file_monitoring()
        
        logging.info("系统运行中，按Ctrl+C退出")
        
        # 保持程序运行
        while True:
            time.sleep(1)
            
    except KeyboardInterrupt:
        logging.info("接收到退出信号")
    except Exception as e:
        logging.error(f"系统运行出错: {e}")
    finally:
        # 停止文件监控
        detection_system.stop_file_monitoring()
        logging.info("异物入侵检测系统已退出")

if __name__ == "__main__":
    main()