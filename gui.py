import sys
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QPushButton, QLabel, QFileDialog, QMessageBox, QHBoxLayout, QSizePolicy
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
import cv2
import numpy as np

class TrafficGUI(QWidget):
    """
    GUI class with a preview, controls, and count display.
    """
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.video_capture = None
        self.timer = QTimer(self)
        self.is_running = False
        self.init_ui()

    def init_ui(self):
        """
        Initializes the user interface elements.
        """
        self.setWindowTitle("Car_People_Detection")
        # Set the window to an initial size of 800x600 pixels
        self.resize(800, 600)
        
        # Set the minimum size to prevent it from becoming too small
        self.setMinimumSize(800, 600)

        # Main layout
        main_layout = QVBoxLayout(self)

        # Video preview label
        self.video_label = QLabel("Video Preview")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setStyleSheet("border: 2px solid grey; background-color: black;")
        # Set size policy to expand with the window
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding) 
        main_layout.addWidget(self.video_label)

        # Control buttons
        control_layout = QHBoxLayout()
        self.upload_button = QPushButton("Upload Video")
        self.start_button = QPushButton("Start")
        self.stop_button = QPushButton("Stop")
        
        control_layout.addWidget(self.upload_button)
        control_layout.addWidget(self.start_button)
        control_layout.addWidget(self.stop_button)

        main_layout.addLayout(control_layout)

        # Labels for counts
        self.car_count_label = QLabel("Total Cars: 0")
        self.car_count_label.setStyleSheet("font-size: 20px; font-weight: bold;")
        main_layout.addWidget(self.car_count_label)
        
        self.person_count_label = QLabel("Total People: 0")
        self.person_count_label.setStyleSheet("font-size: 20px; font-weight: bold;")
        main_layout.addWidget(self.person_count_label)

        self.setLayout(main_layout)

        # Connect button signals
        self.upload_button.clicked.connect(self.upload_video)
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button.clicked.connect(self.stop_detection)
        self.timer.timeout.connect(self.update_frame)
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(False)
            
    def upload_video(self):
        """
        Opens a file dialog to select and load a video file.
        """
        file_path, _ = QFileDialog.getOpenFileName(self, "Select Video File", "", "Video Files (*.mp4 *.avi)")
        if file_path:
            self.video_capture = cv2.VideoCapture(file_path)
            if not self.video_capture.isOpened():
                QMessageBox.warning(self, "Error", "Could not open video file.")
                self.video_capture = None
                return
            
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.is_running = False
            self.timer.stop()
            
            ret, first_frame = self.video_capture.read()
            if ret:
                self.update_display(first_frame)
            self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def start_detection(self):
        """
        Starts the detection process and video stream.
        """
        if self.video_capture and self.video_capture.isOpened() and not self.is_running:
            self.is_running = True
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.timer.start(30)

    def stop_detection(self):
        """
        Stops the detection process and video stream.
        """
        if self.is_running:
            self.is_running = False
            self.start_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.timer.stop()
            
    def update_frame(self):
        """
        Reads a frame, processes it, and updates the display.
        """
        ret, frame = self.video_capture.read()
        if not ret:
            self.stop_detection()
            QMessageBox.information(self, "Finished", "End of video stream.")
            return

        processed_frame = self.detector.detect_traffic(frame)
        
        self.car_count_label.setText(f"Total Cars: {self.detector.total_cars}")
        self.person_count_label.setText(f"Total People: {self.detector.total_people}")
        
        self.update_display(processed_frame)

    def update_display(self, frame):
        """
        Converts and displays a video frame on the QLabel.
        """
        try:
            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_image.shape
            bytes_per_line = ch * w
            qt_image = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
            
            pixmap = QPixmap.fromImage(qt_image)
            scaled_pixmap = pixmap.scaled(self.video_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.video_label.setPixmap(scaled_pixmap)
        except Exception as e:
            print(f"Error updating display: {e}")

    def closeEvent(self, event):
        """
        Releases the video capture object when the window is closed.
        """
        if self.video_capture and self.video_capture.isOpened():
            self.video_capture.release()
        event.accept()

    def resizeEvent(self, event):
        """
        Handles window resizing by updating the video display.
        """
        super().resizeEvent(event)
        # Re-display the last frame to ensure it's scaled correctly after a resize
        if self.video_capture and self.video_capture.isOpened():
            ret, frame = self.video_capture.read()
            if ret:
                self.update_display(frame)
            self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, self.video_capture.get(cv2.CAP_PROP_POS_FRAMES) - 1)