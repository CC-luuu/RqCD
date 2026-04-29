


          
# 基于OpenCV的智能异物入侵检测系统 - AI代码生成需求提示词

## 项目概述
请生成一个完整的Python异物入侵检测系统，基于OpenCV的MOG2背景减除算法，具备文件监控、多ROI区域检测、分区域精度控制和实时结果输出功能。

## 核心技术栈
- **主要库**: OpenCV (cv2), NumPy, Pandas, PIL, threading
- **算法**: MOG2背景减除算法
- **日志系统**: logging with TimedRotatingFileHandler (按日轮换，UTF-8编码)
- **数据格式**: CSV文件存储ROI坐标和检测结果

## 系统架构设计

### 1. 文件夹结构配置
```
项目根目录/
├── background_images/     # 背景建模图片(5张)
├── detection_image/       # 检测图片文件夹
│   ├── detection_image0.jpg
│   ├── detection_image1.jpg
│   ├── detection_image2.jpg
│   ├── detection_image_low0.jpg
│   ├── detection_image_low1.jpg
│   ├── image_num.txt      # 图片编号控制文件
│   └── image_num_low.txt  # 处理完成标记文件
├── detected_changes/      # 检测到变化时的结果
├── result/               # 最新检测结果
├── background_model_results/ # 背景模型图像
├── roi_coordinates.csv   # ROI区域坐标
├── roi_time.csv         # 时间段统计数据
├── result_information0.csv # 编号0的检测详细信息
├── result_information1.csv # 编号1的检测详细信息
└── result_information2.csv # 编号2的检测详细信息
```

### 2. 核心配置参数
- **图片格式支持**: jpg, jpeg, png, bmp, tiff
- **背景建模图片数量**: 5张
- **分辨率缩放**: 0.5倍 (RESOLUTION_SCALE)
- **文件监控间隔**: 背景图片30秒，image_num.txt文件1秒，ROI坐标30秒
- **最大ROI区域数**: 3个

## 关键功能模块详细需求

### 3. 图片编号监控系统（核心功能）
**实现步骤**:
1. **持续监控**: 每1秒检查`detection_image/image_num.txt`文件的修改时间
2. **读取编号**: 当文件变更时，读取文件中的数字作为变量X
3. **图片处理流程**:
   ```python
   # 读取指定编号的图片
   image_path = f"detection_image/detection_image{X}.jpg"
   frame = cv2.imread(image_path)
   
   # 降分辨率处理
   resized_frame = cv2.resize(frame, None, fx=RESOLUTION_SCALE, fy=RESOLUTION_SCALE)
   
   # 保存降分辨率图片
   low_res_path = f"detection_image/detection_image_low{X}.jpg"
   cv2.imwrite(low_res_path, resized_frame)
   ```
4. **执行异物检测**: 使用降分辨率图片进行背景减除和异物检测
5. **结果文件命名**: 生成的CSV文件命名为`result_information{X}.csv`
6. **完成标记**: 所有处理完成后，创建`image_num_low.txt`文件并写入数字X

### 4. 文件监控线程实现
```python
def file_monitor_thread():
    global image_num_last_modified, current_image_num
    
    while monitoring_active:
        # 检查image_num.txt文件变化
        current_modified = get_file_modified_time("detection_image/image_num.txt")
        
        if current_modified != image_num_last_modified:
            image_num_last_modified = current_modified
            
            # 读取新的图片编号
            new_image_num = read_image_num_from_file()
            
            if new_image_num != current_image_num:
                current_image_num = new_image_num
                logging.info(f"检测到图片编号变化: {new_image_num}")
                
                # 处理指定编号的图片
                process_image_by_number(new_image_num)
        
        time.sleep(1)  # 每秒检查一次
```

### 5. 图片编号处理函数
```python
def process_image_by_number(image_num):
    """根据图片编号处理指定图片"""
    
    # 1. 构建图片路径
    detection_image_path = f"detection_image/detection_image{image_num}.jpg"
    detection_image_low_path = f"detection_image/detection_image_low{image_num}.jpg"
    
    # 2. 检查图片是否存在
    if not os.path.exists(detection_image_path):
        logging.error(f"图片不存在: {detection_image_path}")
        return
    
    # 3. 降分辨率处理
    if image_low(detection_image_path, detection_image_low_path):
        logging.info(f"降分辨率图片已生成: {detection_image_low_path}")
        
        # 4. 执行异物检测
        perform_detection_with_current_model_and_num(backSub_global, roi_regions_global, detection_image_path, image_num)
        
        # 5. 生成完成标记文件
        write_image_num_low_file(image_num)
```

### 6. 辅助函数实现
```python
def read_image_num_from_file():
    """从image_num.txt文件读取图片编号"""
    try:
        with open("detection_image/image_num.txt", 'r') as f:
            content = f.read().strip()
            return int(content)
    except Exception as e:
        logging.error(f"读取图片编号失败: {e}")
        return None

def write_image_num_low_file(image_num):
    """写入处理完成标记文件"""
    try:
        with open("detection_image/image_num_low.txt", 'w') as f:
            f.write(str(image_num))
        logging.info(f"已生成处理完成标记: image_num_low.txt = {image_num}")
    except Exception as e:
        logging.error(f"写入完成标记失败: {e}")

def image_low(input_path, output_path):
    """生成降分辨率图片"""
    try:
        frame = cv2.imread(input_path)
        if frame is None:
            return False
        
        # 降分辨率
        resized_frame = cv2.resize(frame, None, fx=RESOLUTION_SCALE, fy=RESOLUTION_SCALE)
        
        # 保存
        cv2.imwrite(output_path, resized_frame)
        return True
    except Exception as e:
        logging.error(f"降分辨率处理失败: {e}")
        return False
```

### 7. 异物检测函数修改
```python
def perform_detection_with_current_model_and_num(backSub, roi_regions, detection_image_path, image_num):
    """使用指定图片编号执行检测"""
    
    # 读取图片
    frame = cv2.imread(detection_image_path)
    if frame is None:
        logging.error(f"无法读取检测图片: {detection_image_path}")
        return
    
    # 执行检测逻辑...
    # (背景减除、ROI检测、结果绘制等)
    
    # 保存结果到指定编号的CSV文件
    result_csv_path = f"result_information{image_num}.csv"
    result_information(detection_results, result_csv_path, image_num)
```

### 8. 结果信息记录函数
```python
def result_information(detection_data, csv_filename, image_num):
    """记录检测结果到指定编号的CSV文件"""
    
    try:
        # 准备数据
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # 写入CSV文件
        with open(csv_filename, 'w', newline='', encoding='utf-8-sig') as csvfile:
            fieldnames = ['时间戳', '图片编号', 'ROI1面积', 'ROI2面积', 'ROI3面积', '检测状态']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            writer.writerow({
                '时间戳': timestamp,
                '图片编号': image_num,
                'ROI1面积': roi1_area,
                'ROI2面积': roi2_area,
                'ROI3面积': roi3_area,
                '检测状态': '已完成'
            })
        
        logging.info(f"检测结果已保存到: {csv_filename}")
        
    except Exception as e:
        logging.error(f"保存检测结果失败: {e}")
```

### 9. 全局变量管理
```python
# 图片编号监控相关全局变量
image_num_last_modified = None  # image_num.txt最后修改时间
current_image_num = None        # 当前处理的图片编号

# 其他全局变量
backSub_global = None           # 全局背景减除器
roi_regions_global = []         # 全局ROI区域列表
roi1_area, roi2_area, roi3_area = 0, 0, 0  # ROI区域面积统计
```

### 10. 主函数流程
```python
def main():
    global backSub_global, roi_regions_global, image_num_last_modified, current_image_num
    
    # 1. 初始化系统
    logging.info("=== 异物检测系统启动 ===")
    
    # 2. 验证文件夹结构
    is_valid, background_files, roi_regions = validate_folder_structure()
    if not is_valid:
        return
    
    # 3. 创建背景减除器并建模
    backSub_global = cv2.createBackgroundSubtractorMOG2(history=50, varThreshold=200, detectShadows=False)
    build_background_model(backSub_global, background_files)
    
    # 4. 初始化图片编号监控
    image_num_last_modified = get_file_modified_time("detection_image/image_num.txt")
    current_image_num = read_image_num_from_file()
    
    # 5. 启动文件监控
    start_file_monitoring()
    
    # 6. 进入主循环
    logging.info("系统已启动，等待图片编号变化...")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logging.info("系统正在关闭...")
        stop_file_monitoring()
```

## 实现要点总结

1. **核心监控机制**: 每秒检查`image_num.txt`文件变化
2. **动态图片处理**: 根据编号X读取`detection_image{X}.jpg`
3. **文件命名规则**: 
   - 降分辨率图片: `detection_image_low{X}.jpg`
   - 结果CSV: `result_information{X}.csv`
   - 完成标记: `image_num_low.txt`
4. **处理流程**: 读取编号 → 降分辨率 → 异物检测 → 保存结果 → 生成标记
5. **错误处理**: 文件不存在、读取失败等异常情况的处理
6. **日志记录**: 详细记录每个步骤的执行状态

请根据以上详细需求生成完整的Python代码，确保图片编号监控和处理流程能够正确实现。
        