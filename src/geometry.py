import math

def calculate_center(p1, p2):
    cx = (p1[0] + p2[0]) // 2
    cy = (p1[1] + p2[1]) // 2
    return cx, cy

def calculate_distance(p1, p2):
    return int(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))

def calculate_angle(p1, p2):
    return math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))
