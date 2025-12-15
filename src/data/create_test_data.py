import cv2
import numpy as np
from pathlib import Path

def create_varied_video(output_path, pattern_type, num_frames=75):
    """Create video with varied mouth movements based on pattern type"""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, 25.0, (640, 480))
    
    # Different animation patterns for different visemes
    if pattern_type == 0:
        # Wide open/close (aa sound - viseme 8)
        mouth_height = lambda i: 25 + 20 * abs(np.sin(i * 0.15))
        mouth_width = lambda i: 45
        phonemes = "0 600 sil\n600 1800 aa\n1800 2400 aa\n2400 3000 sil\n"
    elif pattern_type == 1:
        # Tight lips (ih sound - viseme 9)
        mouth_height = lambda i: 10 + 8 * abs(np.sin(i * 0.2))
        mouth_width = lambda i: 35
        phonemes = "0 600 sil\n600 1800 ih\n1800 2400 ih\n2400 3000 sil\n"
    elif pattern_type == 2:
        # Lip press (p/b/m - viseme 1)
        mouth_height = lambda i: 3 + 2 * abs(np.sin(i * 0.3))
        mouth_width = lambda i: 40
        phonemes = "0 500 sil\n500 1000 p\n1000 1500 aa\n1500 2000 b\n2000 2500 aa\n2500 3000 sil\n"
    elif pattern_type == 3:
        # Teeth gap (t/d/s - viseme 4)
        mouth_height = lambda i: 12 + 6 * abs(np.sin(i * 0.25))
        mouth_width = lambda i: 38
        phonemes = "0 500 sil\n500 1200 t\n1200 1700 aa\n1700 2200 s\n2200 2700 ih\n2700 3000 sil\n"
    else:
        # Varied sequence
        mouth_height = lambda i: 18 + 12 * abs(np.sin(i * 0.18 + pattern_type))
        mouth_width = lambda i: 40 + 5 * np.sin(i * 0.1)
        phonemes = "0 500 sil\n500 1000 b\n1000 1500 aa\n1500 2000 t\n2000 2500 ih\n2500 3000 sil\n"
    
    for i in range(num_frames):
        frame = np.ones((480, 640, 3), dtype=np.uint8) * 200
        
        # Draw face
        cv2.circle(frame, (280, 220), 5, (0, 0, 0), -1)  # Left eye
        cv2.circle(frame, (360, 220), 5, (0, 0, 0), -1)  # Right eye
        
        # Draw mouth with VARIED shape
        h = int(mouth_height(i))
        w = int(mouth_width(i))
        cv2.ellipse(frame, (320, 300), (w, h), 0, 0, 360, (50, 50, 50), -1)
        
        # Add some noise to landmarks (more realistic)
        noise = np.random.randint(-2, 3, (480, 640, 3))
        frame = np.clip(frame.astype(int) + noise, 0, 255).astype(np.uint8)
        
        out.write(frame)
    
    out.release()
    return phonemes

# Create folders
Path("data/raw/GRID_test/s1/video/mpg_6000").mkdir(parents=True, exist_ok=True)
Path("data/raw/GRID_test/s1/align").mkdir(parents=True, exist_ok=True)
Path("data/raw/GRID_test/s2/video/mpg_6000").mkdir(parents=True, exist_ok=True)
Path("data/raw/GRID_test/s2/align").mkdir(parents=True, exist_ok=True)

print("Generating IMPROVED varied test videos...")

# Generate videos with different patterns
for speaker in ['s1', 's2']:
    for i in range(1, 11):
        video_path = f"data/raw/GRID_test/{speaker}/video/mpg_6000/test{i:03d}.mp4"
        align_path = f"data/raw/GRID_test/{speaker}/align/test{i:03d}.align"
        
        # Cycle through patterns
        pattern = (i - 1) % 5
        phonemes = create_varied_video(video_path, pattern)
        
        with open(align_path, 'w') as f:
            f.write(phonemes)
        
        print(f"Created {video_path} (pattern {pattern})")

print("\n✅ Done! Created 20 IMPROVED varied test videos")
print("Each video now has distinctive mouth shapes for different visemes.")
