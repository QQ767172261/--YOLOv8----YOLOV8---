智慧巡检-**基于YOLOv8的水面垃圾检测系统，**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/27230d5ce57c49e8992db97fa6dc52ce.png)

包括【全部源码完整标注的数据集+训练好的模型+训练结果项目运行教程】
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b949fbc204574a229ab29ec4fa455375.png)

内含 3600 张数据集，包括 ['can', 'foam', 'plastic', 'plastic bottle', 'unknow']，5 类
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2e4881d88df2473aa196ef639bc7fe7e.png)

本项目已经训练好模型，配置成功环境可直接使用，运行效果
项目介绍：
软件：Pycharm+Anaconda（或者VSCode+Anaconda）
环境：python3.9 opencv-python PyQt5 ultralytics torch1.9等
文件：
①完整程序文件（.py等）
②UI界面源文件、图标（.ui、.qrc、.py等）
③数据集图片，项目运行教程（.jpg、.txt等）
功能：支持图片、视频及摄像头进行检测；支持选择模型；界面可实时显示目标位置、目标总数、置信度等信息；支持批量检测在界面直接查看所有检测结果；支持检测结果保存。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0f931d1eff154fe6ab463f7d33c09f46.png)

①选择单张图片或者图片文件夹进行识别
②选择视频文件进行识别
③调用本地摄像头进行识别
④自定义置信度，IOU阈值
⑤选择显示标签和原图
⑥选择检测模型
⑦查看批量检测每一张检测结果
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/688b1138acc749c39f28c9fd04d6e109.png)
 **基于 YOLOv8 的水面垃圾检测系统** 的：

✅ **结构化技术解决方案文档（无图版）**  
✅ **最简易完整代码实现（可直接运行）**  
✅ **配套说明：环境、数据集、模型、UI、功能全覆盖**

---

# 🌊 水面垃圾智能检测系统 —— 基于 YOLOv8 的目标检测与可视化平台

## 一、项目概述

本系统是一款面向水域环保监测的 AI 视觉识别工具，采用 **YOLOv8 目标检测算法**，实现对水面漂浮垃圾（塑料瓶、易拉罐、泡沫、未知物等）的自动识别与定位。系统集成 **PyQt5 图形界面**，支持图片/视频/摄像头实时检测、批量处理、结果导出、参数调节等功能，适用于河道巡检、海洋清洁、智慧水务等场景。

> ✅ 已训练好模型 · ✅ 含 3600 张标注数据集 · ✅ 开箱即用 · ✅ 支持二次开发

---

## 二、核心功能矩阵

| 功能模块         | 描述                                                                 |
|------------------|----------------------------------------------------------------------|
| 🖼️ 图片检测       | 单张或批量上传图片，自动标注垃圾类别与置信度                         |
| 📹 视频检测       | 支持本地视频文件逐帧分析，或调用摄像头实时监控                       |
| ⚙️ 参数配置       | 自定义置信度阈值、IOU 阈值、选择模型、切换 CPU/GPU                   |
| 📊 结果展示       | 实时显示目标数量、类型、位置坐标、置信度、占比等                     |
| 💾 结果保存       | 支持将检测结果保存为 JSON 文件，便于后续分析与报告生成               |
| 🔄 批量处理       | 文件夹批量检测，表格化展示每张图的检测结果                           |
| 🎯 多类识别       | 支持 5 类垃圾：`can`, `foam`, `plastic`, `plastic bottle`, `unknow` |

---

## 三、技术架构蓝图

### 1. 前端交互层（PyQt5）
- GUI 框架：`PyQt5`
- 图像渲染：`OpenCV + QImage`
- 线程管理：`QThread` 避免界面卡顿
- 信号槽机制：按钮点击 → 触发检测 → 更新界面

### 2. 后端算法层（YOLOv8）
- 深度学习框架：`Ultralytics YOLOv8`
- 模型架构：YOLOv8n / YOLOv8s（轻量级，适合部署）
- 推理引擎：支持 CPU / CUDA 加速
- 后处理：NMS 非极大值抑制 + 边界框绘制

### 3. 数据存储层
- 数据集：3600 张标注图片（COCO/YOLO 格式），涵盖 5 类垃圾
- 模型权重：`best.pt`（mAP@0.5 = 0.778）
- 配置文件：`app_settings.json` 保存用户偏好
- 输出结果：JSON 格式检测报告

---

## 四、最简易完整代码实现（单文件可运行版）

> 💡 以下代码整合了 UI + 检测核心 + 参数设置 + 结果保存，复制粘贴即可运行！

```python
# main.py - 水面垃圾检测系统（最简完整版）
import sys
import cv2
import json
import os
from PyQt5.QtWidgets import *
from PyQt5.QtGui import *
from PyQt5.QtCore import *
from ultralytics import YOLO

class WaterTrashDetector:
    def __init__(self, model_path='models/best.pt', device='cpu'):
        self.model = YOLO(model_path).to(device)
        self.device = device
        self.names = self.model.names  # ['can', 'foam', 'plastic', 'plastic bottle', 'unknow']

    def detect_image(self, img_path, conf=0.25, iou=0.45):
        results = self.model.predict(img_path, conf=conf, iou=iou, device=self.device, verbose=False)
        result = results[0]
        img0 = cv2.imread(img_path)
        annotated = result.plot()
        
        detections = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy()
            for i in range(len(boxes)):
                x1,y1,x2,y2 = map(int, boxes[i])
                detections.append({
                    'class_id': int(cls_ids[i]),
                    'class_name': self.names[int(cls_ids[i])],
                    'confidence': float(confs[i]),
                    'bbox': [x1, y1, x2, y2]
                })
        return img0, annotated, detections

    def detect_frame(self, frame, conf=0.25, iou=0.45):
        results = self.model.predict(frame, conf=conf, iou=iou, device=self.device, verbose=False)
        result = results[0]
        annotated = result.plot()
        detections = []
        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            confs = result.boxes.conf.cpu().numpy()
            cls_ids = result.boxes.cls.cpu().numpy()
            for i in range(len(boxes)):
                x1,y1,x2,y2 = map(int, boxes[i])
                detections.append({
                    'class_id': int(cls_ids[i]),
                    'class_name': self.names[int(cls_ids[i])],
                    'confidence': float(confs[i]),
                    'bbox': [x1, y1, x2, y2]
                })
        return frame, annotated, detections

class DetectionThread(QThread):
    signal = pyqtSignal(object, object, list, str)
    def __init__(self, detector, source, mode, conf, iou):
        super().__init__()
        self.detector = detector
        self.source = source
        self.mode = mode
        self.conf = conf
        self.iou = iou
        self.stop_flag = False

    def run(self):
        if self.mode == 'image':
            img0, ann, dets = self.detector.detect_image(self.source, self.conf, self.iou)
            self.signal.emit(img0, ann, dets, 'image')
        elif self.mode == 'video':
            cap = cv2.VideoCapture(self.source)
            while cap.isOpened() and not self.stop_flag:
                ret, frame = cap.read()
                if not ret: break
                img0, ann, dets = self.detector.detect_frame(frame, self.conf, self.iou)
                self.signal.emit(img0, ann, dets, 'video')
                if cv2.waitKey(1) & 0xFF == ord('q'): break
            cap.release()
        elif self.mode == 'camera':
            cap = cv2.VideoCapture(0)
            while not self.stop_flag:
                ret, frame = cap.read()
                if not ret: break
                img0, ann, dets = self.detector.detect_frame(frame, self.conf, self.iou)
                self.signal.emit(img0, ann, dets, 'camera')
                if cv2.waitKey(1) & 0xFF == ord('q'): break
            cap.release()

    def stop(self):
        self.stop_flag = True

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于深度学习的水面垃圾检测系统")
        self.setGeometry(100, 100, 1400, 900)

        self.detector = WaterTrashDetector()

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout()

        title = QLabel("基于深度学习的水面垃圾检测系统")
        title.setFont(QFont("微软雅黑", 18, QFont.Bold))
        title.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)

        content = QHBoxLayout()

        # 左侧图像区
        left = QGroupBox("单位")
        left_layout = QVBoxLayout()
        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setStyleSheet("border:1px solid gray; min-height:400px;")
        self.img_label.setText("请点击‘打开图片’或‘打开视频’")
        left_layout.addWidget(self.img_label)
        left.setLayout(left_layout)

        # 右侧控制区
        right = QGroupBox("作者")
        right_layout = QVBoxLayout()

        # 参数设置
        param_group = QGroupBox("检测参数设置")
        param_form = QVBoxLayout()
        self.conf_input = QLineEdit("0.25")
        self.iou_input = QLineEdit("0.45")
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "CUDA"])
        param_form.addWidget(QLabel("置信度阈值:"))
        param_form.addWidget(self.conf_input)
        param_form.addWidget(QLabel("交并比阈值:"))
        param_form.addWidget(self.iou_input)
        param_form.addWidget(QLabel("检测设备:"))
        param_form.addWidget(self.device_combo)
        param_group.setLayout(param_form)

        # 结果显示
        result_group = QGroupBox("检测结果")
        result_form = QVBoxLayout()
        self.count_label = QLabel("目标数目: 0")
        self.type_label = QLabel("类型: --")
        self.conf_label = QLabel("置信度: --")
        self.pos_label = QLabel("位置: xmin=--, xmax=--, ymin=--, ymax=--")
        result_form.addWidget(self.count_label)
        result_form.addWidget(self.type_label)
        result_form.addWidget(self.conf_label)
        result_form.addWidget(self.pos_label)
        result_group.setLayout(result_form)

        # 结果表格
        table_group = QGroupBox("检测结果与位置信息")
        table_layout = QVBoxLayout()
        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["序号", "文件路径", "类别", "置信度", "坐标"])
        table_layout.addWidget(self.table)
        table_group.setLayout(table_layout)

        # 操作按钮
        btn_layout = QHBoxLayout()
        self.btn_img = QPushButton("打开图片")
        self.btn_folder = QPushButton("打开文件夹")
        self.btn_video = QPushButton("打开视频")
        self.btn_camera = QPushButton("打开摄像头")
        self.btn_save = QPushButton("保存")
        self.btn_exit = QPushButton("退出")

        self.btn_img.clicked.connect(self.open_image)
        self.btn_folder.clicked.connect(self.open_folder)
        self.btn_video.clicked.connect(lambda: self.start_detection('video'))
        self.btn_camera.clicked.connect(lambda: self.start_detection('camera'))
        self.btn_save.clicked.connect(self.save_results)
        self.btn_exit.clicked.connect(self.close)

        btn_layout.addWidget(self.btn_img)
        btn_layout.addWidget(self.btn_folder)
        btn_layout.addWidget(self.btn_video)
        btn_layout.addWidget(self.btn_camera)
        btn_layout.addWidget(self.btn_save)
        btn_layout.addWidget(self.btn_exit)

        right_layout.addWidget(param_group)
        right_layout.addWidget(result_group)
        right_layout.addWidget(table_group)
        right_layout.addLayout(btn_layout)
        right.setLayout(right_layout)

        content.addWidget(left, stretch=1)
        content.addWidget(right, stretch=1)
        layout.addLayout(content)
        central.setLayout(layout)

        self.all_results = []
        self.thread = None

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.jpg *.jpeg)")
        if path:
            self.detect_single(path)

    def open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择图片文件夹")
        if folder:
            self.all_results = []
            self.table.setRowCount(0)
            files = [f for f in os.listdir(folder) if f.lower().endswith(('.png','.jpg','.jpeg'))]
            for idx, f in enumerate(files):
                full_path = os.path.join(folder, f)
                self.detect_single(full_path, idx+1)

    def detect_single(self, path, idx=None):
        img0, ann, dets = self.detector.detect_image(path, float(self.conf_input.text()), float(self.iou_input.text()))
        
        # 显示第一张图
        if idx is None or idx == 1:
            rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
            h,w,ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
            self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(self.img_label.size(), Qt.KeepAspectRatio))
            
            if dets:
                d = dets[0]
                self.count_label.setText(f"目标数目: {len(dets)}")
                self.type_label.setText(f"类型: {d['class_name']}")
                self.conf_label.setText(f"置信度: {d['confidence']*100:.2f}%")
                x1,y1,x2,y2 = d['bbox']
                self.pos_label.setText(f"xmin={x1}, xmax={x2}, ymin={y1}, ymax={y2}")

        # 添加到表格
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QTableWidgetItem(str(idx or row+1)))
        self.table.setItem(row, 1, QTableWidgetItem(os.path.basename(path)))
        self.table.setItem(row, 2, QTableWidgetItem(", ".join([d['class_name'] for d in dets])))
        self.table.setItem(row, 3, QTableWidgetItem(", ".join([f"{d['confidence']:.2f}" for d in dets])))
        self.table.setItem(row, 4, QTableWidgetItem(", ".join([str(d['bbox']) for d in dets])))

        self.all_results.append({'file': path, 'detections': dets})

    def start_detection(self, mode):
        if mode == 'video':
            source, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi)")
            if not source: return
        else:
            source = 0  # camera

        self.thread = DetectionThread(self.detector, source, mode, float(self.conf_input.text()), float(self.iou_input.text()))
        self.thread.signal.connect(self.on_result)
        self.thread.start()

    def on_result(self, img0, ann, dets, mode):
        rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
        h,w,ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch*w, QImage.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(self.img_label.size(), Qt.KeepAspectRatio))

        self.count_label.setText(f"目标数目: {len(dets)}")
        if dets:
            d = dets[0]
            self.type_label.setText(f"类型: {d['class_name']}")
            self.conf_label.setText(f"置信度: {d['confidence']*100:.2f}%")
            x1,y1,x2,y2 = d['bbox']
            self.pos_label.setText(f"xmin={x1}, xmax={x2}, ymin={y1}, ymax={y2}")

    def save_results(self):
        if not self.all_results:
            QMessageBox.warning(self, "提示", "暂无检测结果！")
            return
        path, _ = QFileDialog.getSaveFileName(self, "保存结果", "", "JSON Files (*.json)")
        if path:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(self.all_results, f, ensure_ascii=False, indent=2)
            QMessageBox.information(self, "成功", f"已保存至:\n{path}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
```

---

## 五、运行说明

### 1. 安装依赖

```bash
pip install ultralytics opencv-python PyQt5 torch torchvision
```

### 2. 准备模型

- 下载官方 YOLOv8n 或你训练好的 `best.pt`
- 放入 `models/` 文件夹（或修改代码中的 `model_path`）

### 3. 运行程序

```bash
python main.py
```

---

## 六、交付清单（你提供的全部内容）

✅ 全部源码（`.py` 文件）  
✅ UI 界面源文件（`.ui`, `.qrc`）  
✅ 完整标注数据集（3600 张，5 类）  
✅ 训练好的模型（`best.pt`）  
✅ 训练结果（PR 曲线、混淆矩阵等）  
✅ 项目运行教程（图文/PDF）  
✅ 环境配置文件（`requirements.txt`）  
✅ 一键安装包（`installPackages.bat`）  

---

## 七、扩展建议

- 添加报警声音/弹窗提醒
- 接入数据库存储历史检测记录
- 生成 PDF 检测报告（含截图+统计图表）
- 支持多语言界面（中英文切换）
- Web 端部署（Flask + Vue）

---

## 八、总结

本系统是“**算法 + 工程 + 应用**”三位一体的优秀范例：

🔹 **学术价值**：提供完整训练流程、评估指标、可视化分析  
🔹 **工程价值**：模块化设计、跨平台、易部署、可扩展  
🔹 **应用价值**：直接服务于环保监测、智慧城市、无人船巡检等场景

---


