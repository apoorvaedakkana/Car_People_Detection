import numpy as np

# A dictionary to hold color ranges in HSV format.
COLOR_RANGES = {
    'blue': [(np.array([100, 150, 0]), np.array([140, 255, 255]))],
    # Add other colors as needed
}

def get_hsv_range(color_name):
    """Returns the HSV range for a given color."""
    return COLOR_RANGES.get(color_name.lower(), [])

def get_bgr_color(color_name):
    """Returns the BGR color tuple for drawing rectangles."""
    colors = {
        'red': (0, 0, 255),
        'blue': (255, 0, 0),
        'green': (0, 255, 0),
        'white': (255, 255, 255)
    }
    return colors.get(color_name.lower(), (255, 255, 255))