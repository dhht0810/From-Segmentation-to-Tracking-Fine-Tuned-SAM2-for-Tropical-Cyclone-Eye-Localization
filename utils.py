import numpy as np

import math
# Constants
# Define geographic extent
LON_MIN, LON_MAX = 100, 150     # only map area
LAT_MIN, LAT_MAX = 0, 30

# Define pixel range for map content only (manually measured or known)
MAP_LEFT = 240      # pixels from left edge of image to map start
MAP_RIGHT = 3355    # pixels where map ends
MAP_TOP = 150        # pixels from top to map
MAP_BOTTOM = 2015    # pixels from top to bottom of map

# Compute map width/height in pixels
MAP_WIDTH = MAP_RIGHT - MAP_LEFT
MAP_HEIGHT = MAP_BOTTOM - MAP_TOP


def haversine(lon1, lat1, lon2, lat2):
    R = 6371.0  # Earth radius in kilometers

    # Convert degrees to radians
    lon1_rad, lat1_rad = math.radians(lon1), math.radians(lat1)
    lon2_rad, lat2_rad = math.radians(lon2), math.radians(lat2)

    # Differences
    dlon = lon2_rad - lon1_rad
    dlat = lat2_rad - lat1_rad

    # Haversine formula
    a = math.sin(dlat / 2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon / 2)**2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    return R * c

def lonlat_to_pixels(lon, lat):
    x_norm = (lon - LON_MIN) / (LON_MAX - LON_MIN)
    y_norm = 1 - (lat - LAT_MIN) / (LAT_MAX - LAT_MIN)
    px = MAP_LEFT + x_norm * MAP_WIDTH
    py = MAP_TOP + y_norm * MAP_HEIGHT
    return np.array([[px, py]], dtype=np.float32)

def get_centroid_and_distance(mask, gt_x, gt_y, gt_lon, gt_lat):
    mask_2d = mask.squeeze()
    ys, xs = np.nonzero(mask_2d)
    if len(xs) == 0 or len(ys) == 0:
        return None

    # skeleton, distance, max_dist_idx = get_skeleton_and_distance(mask_2d)
    # cx, cy = max_dist_idx[1], max_dist_idx[0]  #
    cx,cy = np.mean(xs), np.mean(ys)  # Use mean of non-zero coordinates
    if cx is None or cy is None:
        return None
    
    cx_map = cx - MAP_LEFT
    cy_map = cy - MAP_TOP
    lon_pred = LON_MIN + (cx_map / MAP_WIDTH) * (LON_MAX - LON_MIN)
    lat_pred = LAT_MIN + (1 - (cy_map / MAP_HEIGHT)) * (LAT_MAX - LAT_MIN)
    geo_dist_km = haversine(lon_pred, lat_pred, gt_lon, gt_lat)
    pixel_dist = np.sqrt((cx - gt_x) ** 2 + (cy - gt_y) ** 2)

    return {
        "cx": cx,
        "cy": cy,
        "lon_pred": lon_pred,
        "lat_pred": lat_pred,
        "geo_dist_km": geo_dist_km,
        "pixel_dist": pixel_dist
    }

