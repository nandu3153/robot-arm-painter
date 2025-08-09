import pygame
import math
import sys
from PIL import Image
from collections import defaultdict, deque
import tkinter as tk
from tkinter import filedialog
import numpy as np
from sklearn.cluster import KMeans
import time

pygame.init()
WIDTH, HEIGHT = 1200, 700
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("3DOF Robot Arm Painter")
clock = pygame.time.Clock()

# Zoom and pan settings
zoom = 1.0
offset = [0, 0]
pan_active = False
pan_start = (0, 0)

# Robot arm dimensions
L1 = 300  
L2 = 350  
L3 = 170  
MAX_REACH = L1 + L2 + L3
base = (150, HEIGHT // 2)
theta1 = theta2 = theta3 = 0
WHITE = (255, 255, 255)
canvas = pygame.Surface((WIDTH, HEIGHT))
canvas.fill(WHITE)

# Stats
start_time = time.time()
total_pixels = 0
painted_pixels = 0
distance_traveled = 0
prev_tip_pos = base

# --- Image upload ---
root = tk.Tk()
root.withdraw()
file_path = filedialog.askopenfilename(title="Select an image to paint",
                                       filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.gif")])
root.destroy()
if not file_path:
    print("No image selected. Exiting.")
    sys.exit(0)

LEFT_MARGIN, RIGHT_MARGIN, TOP_MARGIN, BOTTOM_MARGIN = 120, 40, 20, 20
img = Image.open(file_path).convert('RGB')
img_w, img_h = img.size


# --- Kinematics ---
def inverse_kinematics(x, y):
    dx, dy = x - base[0], y - base[1]
    dist = math.hypot(dx, dy)
    if dist > MAX_REACH:
        return None, None, None
    cos_angle2 = (dx ** 2 + dy ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    cos_angle2 = max(min(cos_angle2, 1.0), -1.0)
    angle2 = math.acos(cos_angle2)
    k1 = L1 + L2 * math.cos(angle2)
    k2 = L2 * math.sin(angle2)
    angle1 = math.atan2(dy, dx) - math.atan2(k2, k1)
    angle3 = -(angle1 + angle2)
    return angle1, angle2, angle3


# --- Ensure all 4 corners fit within reachable space ---
def is_point_reachable(x, y):
    """Test if a point is actually reachable by the robot arm"""
    ik = inverse_kinematics(x, y)
    if None in ik:
        return False
    # Additional check: ensure angles are within reasonable limits
    t1, t2, t3 = ik
    # Check if angles are within reasonable bounds 
    if t1 is not None and t2 is not None and t3 is not None and (
            abs(t1) > math.pi or abs(t2) > math.pi or abs(t3) > math.pi):
        return False
    return True


def fit_image_within_reach(base, img_w, img_h, max_reach, left_margin, right_margin, top_margin, bottom_margin):
    #Position image so all pixels are reachable by the robot arm

    # Simple approach: use a small scale and position close to base
    scale = 0.4  
    new_w, new_h = max(1, int(img_w * scale)), max(1, int(img_h * scale))

    # Position image close to base, centered vertically
    img_x = base[0] + 80  
    img_y = base[1] - new_h // 2 

    return new_w, new_h, (img_x, img_y)


new_w, new_h, img_topleft = fit_image_within_reach(base, img_w, img_h, MAX_REACH, LEFT_MARGIN, RIGHT_MARGIN, TOP_MARGIN,
                                                   BOTTOM_MARGIN)
img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
img_w, img_h = img.size
IMAGE_POS = img_topleft
IMAGE_FRAME = (IMAGE_POS[0], IMAGE_POS[1], img_w, img_h)

# --- K-means palette extraction ---
k = 30
img_np = np.array(img)
pixels_flat = img_np.reshape((-1, 3))
kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto").fit(pixels_flat)
cluster_centers = np.round(kmeans.cluster_centers_).astype(int)
labels = kmeans.labels_
PALETTE = {f"c{i}": tuple(color) for i, color in enumerate(cluster_centers)}
COLOR_ORDER = list(PALETTE.keys())
PAINT_BUCKET_SPACING = (HEIGHT - 60) // k
PAINT_BUCKETS = {color: (40, 30 + i * PAINT_BUCKET_SPACING) for i, color in enumerate(COLOR_ORDER)}

# --- Mapping pixels to clusters ---
color_pixels = defaultdict(list)
for y in range(img_h):
    for x in range(img_w):
        idx = y * img_w + x
        cluster_idx = labels[idx]
        name = f"c{cluster_idx}"
        real_x = IMAGE_POS[0] + x
        real_y = IMAGE_POS[1] + y
        color_pixels[name].append((real_x, real_y))
        total_pixels += 1


# --- Optimization helpers ---
def optimize_path_nearest_neighbor(points):
    if not points:
        return []
    visited = []
    remaining = points.copy()
    current = remaining.pop(0)
    visited.append(current)
    while remaining:
        next_point = min(remaining, key=lambda p: (p[0] - current[0]) ** 2 + (p[1] - current[1]) ** 2)
        remaining.remove(next_point)
        visited.append(next_point)
        current = next_point
    return visited


def group_blobs(pixels, max_dist=2):
    visited = set()
    blobs = []
    pixels_set = set(pixels)
    for p in pixels:
        if p not in visited:
            blob = []
            queue = deque([p])
            visited.add(p)
            while queue:
                current = queue.popleft()
                blob.append(current)
                for dx in [-1, 0, 1]:
                    for dy in [-1, 0, 1]:
                        if dx == 0 and dy == 0:
                            continue
                        neighbor = (current[0] + dx, current[1] + dy)
                        if neighbor in pixels_set and neighbor not in visited:
                            if (neighbor[0] - current[0]) ** 2 + (neighbor[1] - current[1]) ** 2 <= max_dist ** 2:
                                queue.append(neighbor)
                                visited.add(neighbor)
            if blob:
                blobs.append(blob)
    return blobs


# --- Group and optimize strokes ---
color_strokes = defaultdict(list)
for color, px_list in color_pixels.items():
    blobs = group_blobs(px_list)
    for blob in blobs:
        sorted_blob = optimize_path_nearest_neighbor(blob)
        color_strokes[color].append(sorted_blob)


def interpolate_angles(current, target, step):
    if current is None or target is None:
        return 0.0
    diff = target - current
    while diff > math.pi:
        diff -= 2 * math.pi
    while diff < -math.pi:
        diff += 2 * math.pi
    return target if abs(diff) < step else current + step * (1 if diff > 0 else -1)


def get_joint_positions(t1, t2, t3):
    if None in (t1, t2, t3):
        return base, base, base
    x1 = base[0] + L1 * math.cos(t1)
    y1 = base[1] + L1 * math.sin(t1)
    x2 = x1 + L2 * math.cos(t1 + t2)
    y2 = y1 + L2 * math.sin(t1 + t2)
    x3 = x2 + L3 * math.cos(t1 + t2 + t3)
    y3 = y2 + L3 * math.sin(t1 + t2 + t3)
    return (x1, y1), (x2, y2), (x3, y3)


# --- Painting loop ---
DIP_STEP = 0.05
PAINT_STEP = 0.5
PIXELS_PER_FRAME = 4
current_color_index = 0
painting_phase = "dip"
color_pixel_index = 0

running = True
while running:
    screen.fill(WHITE)
    canvas_view = pygame.transform.scale(canvas, (int(WIDTH * zoom), int(HEIGHT * zoom)))
    screen.blit(canvas_view, offset)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                pan_active = True
                pan_start = pygame.mouse.get_pos()
            elif event.button == 4:
                zoom = min(3.0, zoom + 0.1)
            elif event.button == 5:
                zoom = max(0.5, zoom - 0.1)
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                pan_active = False
        elif event.type == pygame.MOUSEMOTION:
            if pan_active:
                dx, dy = event.rel
                offset[0] += dx
                offset[1] += dy

    if current_color_index < len(COLOR_ORDER):
        color_name = COLOR_ORDER[current_color_index]
        rgb = PALETTE[color_name]
        strokes = color_strokes[color_name]
        if painting_phase == "dip":
            dip_x, dip_y = PAINT_BUCKETS[color_name]
            ik = inverse_kinematics(dip_x, dip_y)
            if None not in ik:
                t1_target, t2_target, t3_target = ik
                theta1 = interpolate_angles(theta1, t1_target, DIP_STEP)
                theta2 = interpolate_angles(theta2, t2_target, DIP_STEP)
                theta3 = interpolate_angles(theta3, t3_target, DIP_STEP)
                _, _, tip = get_joint_positions(theta1, theta2, theta3)
                if all(
                        a is not None and b is not None and abs(a - b) < 0.01
                        for a, b in zip((theta1, theta2, theta3), (t1_target, t2_target, t3_target))
                ):
                    painting_phase = "paint"
                    color_pixel_index = 0
        elif painting_phase == "paint":
            if color_pixel_index < len(strokes):
                current_stroke = strokes[color_pixel_index]
                if not current_stroke:
                    color_pixel_index += 1
                else:
                    pixels_this_frame = min(PIXELS_PER_FRAME, len(current_stroke))
                    for _ in range(pixels_this_frame):
                        if not current_stroke:
                            break
                        px, py = current_stroke[0]
                        ik = inverse_kinematics(px, py)
                        if None not in ik:
                            t1_target, t2_target, t3_target = ik
                            theta1 = interpolate_angles(theta1, t1_target, PAINT_STEP)
                            theta2 = interpolate_angles(theta2, t2_target, PAINT_STEP)
                            theta3 = interpolate_angles(theta3, t3_target, PAINT_STEP)
                            _, _, tip = get_joint_positions(theta1, theta2, theta3)
                            if all(a is not None and b is not None and abs(a - b) < 0.02 for a, b in
                                   zip((theta1, theta2, theta3), (t1_target, t2_target, t3_target))):
                                pygame.draw.circle(canvas, rgb, (int(tip[0]), int(tip[1])), 1)
                                distance_traveled += math.hypot(tip[0] - prev_tip_pos[0], tip[1] - prev_tip_pos[1])
                                prev_tip_pos = tip
                                painted_pixels += 1
                                current_stroke.pop(0)
                        else:
                            current_stroke.pop(0)
            else:
                painting_phase = "dip"
                current_color_index += 1
                color_pixel_index = 0

    for name, (x, y) in PAINT_BUCKETS.items():
        pygame.draw.circle(screen, PALETTE[name], (x, y), 10)
        pygame.draw.circle(screen, (0, 0, 0), (x, y), 12, 2)

    joint1, joint2, tip = get_joint_positions(theta1, theta2, theta3)
    pygame.draw.line(screen, (150, 0, 255), base, joint1, 6)
    pygame.draw.line(screen, (150, 0, 255), joint1, joint2, 6)
    pygame.draw.line(screen, (150, 0, 255), joint2, tip, 5)
    pygame.draw.circle(screen, (0, 0, 0), base, 8)
    pygame.draw.circle(screen, (0, 0, 0), joint1, 8)
    pygame.draw.circle(screen, (0, 0, 0), joint2, 6)
    pygame.draw.circle(screen, (0, 0, 0), tip, 5)

    elapsed_time = time.time() - start_time
    percent_complete = (painted_pixels / total_pixels) * 100 if total_pixels else 0
    stats_text = f"{percent_complete:.1f}% | Time: {elapsed_time:.1f}s | Distance: {int(distance_traveled)} px | FPS: {int(clock.get_fps())}"
    font = pygame.font.SysFont(None, 24)
    text_surface = font.render(stats_text, True, (0, 0, 0))
    screen.blit(text_surface, (WIDTH - 400, 10))

    pygame.display.flip()
    clock.tick(120)

pygame.quit()
sys.exit()