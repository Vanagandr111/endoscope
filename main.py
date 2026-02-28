import sys
import cv2
import datetime
import os
import time
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QPushButton, QVBoxLayout, 
                             QLabel, QWidget, QHBoxLayout, QComboBox, QFrame, 
                             QGridLayout, QSlider, QCheckBox, QScrollArea)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt
from pygrabber.dshow_graph import FilterGraph

# Настройки
os.environ["OPENCV_VIDEOIO_LOGGING_LEVEL"] = "0"
os.environ["OPENCV_VIDEOIO_PRIORITY_MSMF"] = "0"

class EndoscopeApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Эндоскоп V8.3 - Final Fix")
        self.setMinimumSize(1280, 900)
        
        # Пути
        self.base_path = "Media"
        self.photo_path = os.path.join(self.base_path, "Photos")
        self.video_path = os.path.join(self.base_path, "Videos")
        for p in [self.photo_path, self.video_path]:
            if not os.path.exists(p): os.makedirs(p)

        self.capture = None
        self.video_writer = None
        self.recording = False
        self.paused = False
        self.record_start_time = 0
        self.elapsed_before_pause = 0
        
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        
        # Настройки
        self.zoom_level = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.brightness = 0
        self.contrast = 1.0
        self.sharpness_mode = "Выкл"
        self.flip_h = False 
        self.flip_v = False
        
        # СТАБИЛИЗАЦИЯ
        self.stab_method = "Выкл"
        self.orb = cv2.ORB_create(nfeatures=1000) 
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.prev_gray = None   
        self.prev_kp = None     
        self.prev_des = None    
        self.smooth_x = 0
        self.smooth_y = 0
        self.smooth_a = 0

        self.is_running = False
        self.prev_time = 0

        self.init_ui()
        self.refresh_cameras()
        self.camera_selector.currentIndexChanged.connect(self.auto_switch_camera)

    def init_ui(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background-color: #121212; color: #E0E0E0; font-family: 'Segoe UI', sans-serif; }
            QPushButton { background-color: #333; border: 1px solid #444; padding: 6px; border-radius: 4px; }
            QPushButton:hover { background-color: #444; }
            QPushButton:disabled { background-color: #222; color: #555; border: 1px solid #333; }
            QFrame#panel { background-color: #1A1A1A; border: 1px solid #333; border-radius: 5px; }
            QLabel#info_val { color: #00FF00; font-weight: bold; font-family: 'Consolas'; }
            QComboBox { background-color: #222; border: 1px solid #444; padding: 4px; color: white; }
            QCheckBox { color: #FF5555; font-weight: bold; spacing: 8px; }
        """)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        # 1. Верх
        top_bar = QHBoxLayout()
        self.camera_selector = QComboBox()
        btn_refresh = QPushButton("🔄 Обновить")
        btn_refresh.clicked.connect(self.refresh_cameras)
        top_bar.addWidget(QLabel("УСТРОЙСТВО:"))
        top_bar.addWidget(self.camera_selector, stretch=1)
        top_bar.addWidget(btn_refresh)
        main_layout.addLayout(top_bar)

        # 2. Видео
        content_layout = QHBoxLayout()
        self.video_container = QLabel("ОЖИДАНИЕ ЗАПУСКА...")
        self.video_container.setAlignment(Qt.AlignCenter)
        self.video_container.setStyleSheet("background-color: #000; border: 2px solid #222;")
        content_layout.addWidget(self.video_container, stretch=1)

        # 3. Боковая панель
        scroll_area = QScrollArea()
        scroll_area.setWidgetResizable(True)
        scroll_area.setFixedWidth(300)
        scroll_area.setStyleSheet("border: none;")
        
        self.side_panel = QFrame(); self.side_panel.setObjectName("panel")
        side_layout = QVBoxLayout(self.side_panel)
        
        # Инфо
        side_layout.addWidget(self.create_label("ДАННЫЕ ПОТОКА", True))
        self.info_grid = QGridLayout()
        self.lbl_res = QLabel("-"); self.lbl_res.setObjectName("info_val")
        self.lbl_fps = QLabel("-"); self.lbl_fps.setObjectName("info_val")
        self.lbl_fmt = QLabel("-"); self.lbl_fmt.setObjectName("info_val")
        self.lbl_zoom = QLabel("-"); self.lbl_zoom.setObjectName("info_val")
        self.add_info_row("Разрешение:", self.lbl_res, 0)
        self.add_info_row("FPS:", self.lbl_fps, 1)
        self.add_info_row("Формат:", self.lbl_fmt, 2)
        self.add_info_row("Зум/Поз:", self.lbl_zoom, 3)
        side_layout.addLayout(self.info_grid)

        # Навигация (СТРЕЛКИ И ЗУМ)
        side_layout.addWidget(self.create_label("ОБЗОР", True))
        joy_grid = QGridLayout()
        
        # Исправленные кнопки (lambda _: ...)
        self.btn_up = QPushButton("▲"); self.btn_up.clicked.connect(lambda _: self.move_view(0, -10))
        self.btn_down = QPushButton("▼"); self.btn_down.clicked.connect(lambda _: self.move_view(0, 10))
        self.btn_left = QPushButton("◄"); self.btn_left.clicked.connect(lambda _: self.move_view(-10, 0))
        self.btn_right = QPushButton("►"); self.btn_right.clicked.connect(lambda _: self.move_view(10, 0))
        self.btn_center = QPushButton("●"); self.btn_center.clicked.connect(self.reset_view)
        
        joy_grid.addWidget(self.btn_up, 0, 1)
        joy_grid.addWidget(self.btn_left, 1, 0)
        joy_grid.addWidget(self.btn_center, 1, 1)
        joy_grid.addWidget(self.btn_right, 1, 2)
        joy_grid.addWidget(self.btn_down, 2, 1)
        side_layout.addLayout(joy_grid)

        zoom_btns = QHBoxLayout()
        self.btn_z_in = QPushButton("+"); self.btn_z_in.clicked.connect(lambda _: self.change_zoom(0.2))
        self.btn_z_out = QPushButton("-"); self.btn_z_out.clicked.connect(lambda _: self.change_zoom(-0.2))
        zoom_btns.addWidget(self.btn_z_out); zoom_btns.addWidget(self.btn_z_in)
        side_layout.addLayout(zoom_btns)

        # Стабилизация
        side_layout.addWidget(self.create_label("РЕЖИМ СТАБИЛИЗАЦИИ", True))
        self.stab_selector = QComboBox()
        self.stab_selector.addItems([
            "Выкл", 
            "EIS: Быстрый (Мягкий)", 
            "EIS: Плавный (Вязкий)", 
            "ORB: Быстрый (Жесткий)", 
            "ORB: Плавный (Вязкий)",
            "ORB: МИКРОСКОП (Гибрид)"
        ])
        self.stab_selector.currentIndexChanged.connect(self.update_stab_mode)
        side_layout.addWidget(self.stab_selector)

        # Картинка
        side_layout.addWidget(self.create_label("НАСТРОЙКИ КАРТИНКИ", True))
        self.cb_flip_h = QCheckBox("↔ Зеркало (Горизонт)")
        self.cb_flip_h.stateChanged.connect(self.toggle_flip_h)
        side_layout.addWidget(self.cb_flip_h)

        self.cb_flip_v = QCheckBox("↕ Переворот (Вертикаль)")
        self.cb_flip_v.stateChanged.connect(self.toggle_flip_v)
        side_layout.addWidget(self.cb_flip_v)

        side_layout.addWidget(QLabel("Яркость:"))
        self.sld_bright = QSlider(Qt.Horizontal); self.sld_bright.setRange(-100, 100); self.sld_bright.valueChanged.connect(self.update_params)
        side_layout.addWidget(self.sld_bright)
        
        side_layout.addWidget(QLabel("Контраст:"))
        self.sld_contrast = QSlider(Qt.Horizontal); self.sld_contrast.setRange(10, 30); self.sld_contrast.setValue(10); self.sld_contrast.valueChanged.connect(self.update_params)
        side_layout.addWidget(self.sld_contrast)
        
        side_layout.addWidget(QLabel("Четкость:"))
        self.sharp_selector = QComboBox(); self.sharp_selector.addItems(["Выкл", "Мягкая", "Максимальная"]); self.sharp_selector.currentIndexChanged.connect(self.update_params)
        side_layout.addWidget(self.sharp_selector)

        side_layout.addStretch()
        scroll_area.setWidget(self.side_panel)
        content_layout.addWidget(scroll_area)
        main_layout.addLayout(content_layout)

        # 4. Низ
        bottom_bar = QHBoxLayout()
        self.btn_start = QPushButton("▶ ЗАПУСК"); self.btn_start.setMinimumWidth(120); self.btn_start.setStyleSheet("background-color: #1b5e20; font-weight: bold;")
        self.btn_start.clicked.connect(self.start_capture)
        self.btn_stop_cam = QPushButton("■ СТОП"); self.btn_stop_cam.setEnabled(False); self.btn_stop_cam.clicked.connect(self.stop_capture)
        bottom_bar.addWidget(self.btn_start); bottom_bar.addWidget(self.btn_stop_cam); bottom_bar.addStretch()

        self.btn_open_folder = QPushButton("📁 ФАЙЛЫ"); self.btn_open_folder.clicked.connect(self.open_media_folder)
        self.btn_pause = QPushButton("⏸"); self.btn_pause.setVisible(False); self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_rec = QPushButton("🔴 ЗАПИСЬ"); self.btn_rec.clicked.connect(self.toggle_record)
        self.btn_photo = QPushButton("📸 ФОТО"); self.btn_photo.setStyleSheet("background-color: #0d47a1; font-weight: bold;"); self.btn_photo.clicked.connect(self.take_photo)

        bottom_bar.addWidget(self.btn_open_folder)
        bottom_bar.addWidget(self.btn_pause)
        bottom_bar.addWidget(self.btn_rec)
        bottom_bar.addWidget(self.btn_photo)
        main_layout.addLayout(bottom_bar)

    def create_label(self, text, bold=False):
        lbl = QLabel(text)
        if bold: lbl.setStyleSheet("color: #0078D7; font-weight: bold; border-bottom: 1px solid #333; margin-top: 5px;")
        return lbl

    def add_info_row(self, text, widget, row):
        self.info_grid.addWidget(QLabel(text), row, 0)
        self.info_grid.addWidget(widget, row, 1)

    def open_media_folder(self):
        path = os.path.realpath(self.base_path)
        os.startfile(path)

    def update_stab_mode(self):
        self.stab_method = self.stab_selector.currentText()
        self.prev_gray = None; self.prev_kp = None; self.prev_des = None
        self.smooth_x, self.smooth_y, self.smooth_a = 0, 0, 0
    
    def toggle_flip_h(self, state):
        self.flip_h = (state == Qt.Checked)
        self.prev_gray = None; self.prev_kp = None 

    def toggle_flip_v(self, state):
        self.flip_v = (state == Qt.Checked)
        self.prev_gray = None; self.prev_kp = None 

    def toggle_record(self):
        if not self.is_running: return
        if not self.recording:
            h, w = self.last_frame_shape[:2]
            filename = os.path.join(self.video_path, f"Rec_{datetime.datetime.now().strftime('%H%M%S')}.mp4")
            self.video_writer = cv2.VideoWriter(filename, cv2.VideoWriter_fourcc(*'mp4v'), 30.0, (w, h))
            self.recording = True; self.paused = False; self.record_start_time = time.time(); self.elapsed_before_pause = 0
            self.btn_rec.setStyleSheet("background-color: #b71c1c; font-weight: bold;"); self.btn_pause.setVisible(True)
        else:
            self.recording = False
            if self.video_writer: self.video_writer.release()
            self.video_writer = None
            self.btn_rec.setText("🔴 ЗАПИСЬ"); self.btn_rec.setStyleSheet("background-color: #333;"); self.btn_pause.setVisible(False)

    def toggle_pause(self):
        if self.recording:
            if not self.paused:
                self.paused = True; self.elapsed_before_pause += time.time() - self.record_start_time
                self.btn_pause.setText("▶"); self.btn_pause.setStyleSheet("background-color: #e65100;")
            else:
                self.paused = False; self.record_start_time = time.time()
                self.btn_pause.setText("⏸"); self.btn_pause.setStyleSheet("background-color: #333;")

    def update_params(self):
        self.brightness = self.sld_bright.value(); self.contrast = self.sld_contrast.value() / 10.0
        self.sharpness_mode = self.sharp_selector.currentText()

    def apply_stabilization(self, frame):
        if "Выкл" in self.stab_method:
            self.prev_gray = None; self.prev_kp = None
            return frame

        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        dx, dy, da = 0, 0, 0
        success = False

        if "ORB" in self.stab_method:
            kp, des = self.orb.detectAndCompute(curr_gray, None)
            if self.prev_kp is not None and self.prev_des is not None and des is not None:
                matches = self.bf.match(self.prev_des, des)
                matches = sorted(matches, key=lambda x:x.distance)
                good = matches[:50]
                if len(good) > 10:
                    src = np.float32([self.prev_kp[m.queryIdx].pt for m in good]).reshape(-1,1,2)
                    dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1,1,2)
                    m, _ = cv2.estimateAffinePartial2D(src, dst)
                    if m is not None:
                        dx, dy = m[0,2], m[1,2]
                        da = np.arctan2(m[1,0], m[0,0])
                        success = True
            self.prev_kp = kp; self.prev_des = des

        elif "EIS" in self.stab_method:
            if self.prev_gray is not None:
                prev_pts = cv2.goodFeaturesToTrack(self.prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=30)
                if prev_pts is not None:
                    curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, curr_gray, prev_pts, None)
                    idx = np.where(status==1)[0]
                    if len(idx) > 10:
                        m, _ = cv2.estimateAffinePartial2D(prev_pts[idx], curr_pts[idx])
                        if m is not None:
                            dx, dy = m[0,2], m[1,2]
                            da = np.arctan2(m[1,0], m[0,0])
                            success = True
            self.prev_gray = curr_gray

        if success:
            alpha = 0.5
            if "Быстрый" in self.stab_method: alpha = 0.5
            elif "Плавный" in self.stab_method: alpha = 0.05
            elif "МИКРОСКОП" in self.stab_method:
                alpha = 0.02
                if np.sqrt(dx*dx + dy*dy) < 2.0: dx, dy, da = 0, 0, 0

            self.smooth_x = self.smooth_x * (1 - alpha) + dx * alpha
            self.smooth_y = self.smooth_y * (1 - alpha) + dy * alpha
            self.smooth_a = self.smooth_a * (1 - alpha) + da * alpha
            
            sm_m = np.zeros((2, 3))
            sm_m[0, 0] = np.cos(self.smooth_a); sm_m[0, 1] = -np.sin(self.smooth_a)
            sm_m[1, 0] = np.sin(self.smooth_a); sm_m[1, 1] = np.cos(self.smooth_a)
            sm_m[0, 2] = -self.smooth_x; sm_m[1, 2] = -self.smooth_y
            
            frame = cv2.warpAffine(frame, sm_m, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)
        
        return frame

    def apply_filters(self, frame):
        frame = cv2.convertScaleAbs(frame, alpha=self.contrast, beta=self.brightness)
        if "Мягкая" in self.sharpness_mode:
            g = cv2.GaussianBlur(frame, (0, 0), 3.0); frame = cv2.addWeighted(frame, 1.5, g, -0.5, 0)
        elif "Максимальная" in self.sharpness_mode:
            k = np.array([[-1,-1,-1], [-1,9,-1], [-1,-1,-1]]); frame = cv2.filter2D(frame, -1, k)
        return frame

    def update_frame(self):
        if not self.is_running or not self.capture: return
        ret, frame = self.capture.read()
        if ret:
            if self.flip_h: frame = cv2.flip(frame, 1)
            if self.flip_v: frame = cv2.flip(frame, 0)

            self.last_frame_shape = frame.shape
            h, w = frame.shape[:2]
            
            frame = self.apply_stabilization(frame)
            frame = self.apply_filters(frame)
            
            # --- РАСЧЕТ ЗУМА ---
            stab_zoom = 1.0
            if "Быстрый" in self.stab_method: stab_zoom = 1.1
            elif "Плавный" in self.stab_method: stab_zoom = 1.25
            elif "МИКРОСКОП" in self.stab_method: stab_zoom = 1.3
            
            eff_zoom = self.zoom_level * stab_zoom
            
            # --- УМНОЕ ОТКЛЮЧЕНИЕ КНОПОК ---
            # Если зум = 1.0 и стаба нет, то стрелки не нужны
            btns_enabled = eff_zoom > 1.01
            self.btn_up.setEnabled(btns_enabled)
            self.btn_down.setEnabled(btns_enabled)
            self.btn_left.setEnabled(btns_enabled)
            self.btn_right.setEnabled(btns_enabled)
            self.btn_center.setEnabled(btns_enabled)

            nw, nh = int(w / eff_zoom), int(h / eff_zoom)
            mx, my = (w-nw)//2, (h-nh)//2
            x1 = max(0, mx + int(mx * self.offset_x / 100))
            y1 = max(0, my + int(my * self.offset_y / 100))
            cropped = frame[y1:min(y1+nh, h), x1:min(x1+nw, w)]
            final_frame = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LANCZOS4)

            if self.recording and not self.paused:
                self.video_writer.write(final_frame)
                dur = self.elapsed_before_pause + (time.time() - self.record_start_time)
                self.btn_rec.setText(f"REC {int(dur)//60:02d}:{int(dur)%60:02d}")

            curr_time = time.time(); fps = 1 / (curr_time - self.prev_time) if self.prev_time else 0; self.prev_time = curr_time
            self.lbl_res.setText(f"{w}x{h}"); self.lbl_fps.setText(f"{fps:.1f}")
            self.lbl_fmt.setText("RGB 24bit"); self.lbl_zoom.setText(f"{eff_zoom:.1f}x (X:{self.offset_x} Y:{self.offset_y})")

            qimg = QImage(cv2.cvtColor(final_frame, cv2.COLOR_BGR2RGB).data, w, h, w * 3, QImage.Format_RGB888)
            self.video_container.setPixmap(QPixmap.fromImage(qimg).scaled(self.video_container.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def auto_switch_camera(self):
        if self.is_running: self.start_capture()

    def refresh_cameras(self):
        self.camera_selector.blockSignals(True); self.camera_selector.clear()
        devices = FilterGraph().get_input_devices()
        for i, name in enumerate(devices): self.camera_selector.addItem(name, i)
        self.camera_selector.blockSignals(False)

    def start_capture(self):
        idx = self.camera_selector.currentData()
        if idx is not None:
            if self.capture: self.capture.release()
            self.capture = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if self.capture.isOpened():
                self.is_running = True; self.timer.start(30)
                self.btn_start.setEnabled(False); self.btn_stop_cam.setEnabled(True)

    def stop_capture(self):
        if self.recording: self.toggle_record()
        self.timer.stop(); self.is_running = False
        if self.capture: self.capture.release(); self.capture = None
        self.btn_start.setEnabled(True); self.btn_stop_cam.setEnabled(False)
        self.video_container.setText("КАМЕРА ОСТАНОВЛЕНА")

    def take_photo(self):
        if not self.is_running: return
        path = os.path.join(self.photo_path, f"Img_{datetime.datetime.now().strftime('%H%M%S')}.jpg")
        self.video_container.pixmap().toImage().save(path, "JPG")
        self.btn_photo.setText("✔"); QTimer.singleShot(800, lambda: self.btn_photo.setText("📸 ФОТО"))

    def move_view(self, dx, dy): self.offset_x = max(-100, min(100, self.offset_x + dx)); self.offset_y = max(-100, min(100, self.offset_y + dy))
    def change_zoom(self, val): self.zoom_level = round(max(1.0, min(10.0, self.zoom_level + val)), 1)
    def reset_view(self): self.offset_x = 0; self.offset_y = 0; self.zoom_level = 1.0
    def closeEvent(self, event): self.stop_capture()

if __name__ == "__main__":
    app = QApplication(sys.argv); win = EndoscopeApp(); win.show(); sys.exit(app.exec_())