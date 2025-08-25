import sys
from PyQt5.QtWidgets import QApplication, QMessageBox
from gui import TrafficGUI
from detector import TrafficDetector

def main():
    """
    Main function to initialize and run the traffic detection application.
    """
    app = QApplication(sys.argv)
    
    try:
        # Initialize the detector.
        detector = TrafficDetector()
        
        # Initialize the GUI and pass the detector object to it.
        gui = TrafficGUI(detector)
        
        # Show the main window.
        gui.show()
        
        # Start the application event loop.
        sys.exit(app.exec_())
    except Exception as e:
        # If any error occurs during initialization, display a critical message box.
        QMessageBox.critical(None, "Initialization Error", f"An error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
