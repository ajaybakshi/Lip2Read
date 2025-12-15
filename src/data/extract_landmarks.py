import cv2
import h5py
import numpy as np
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm
import sys
sys.path.append('src')
from utils.phoneme_mapping import parse_align_file

mp_face_mesh = mp.solutions.face_mesh
LIP_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 
               324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 80, 
               81, 82, 13, 312, 311, 310, 415, 321, 375, 291, 61, 
               146, 91, 181, 84, 17]

def extract_from_video(video_path, align_path):
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    
    landmarks_list = []
    
    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)
            
            if results.multi_face_landmarks:
                face_landmarks = results.multi_face_landmarks[0]
                lip_coords = []
                for idx in LIP_INDICES:
                    lm = face_landmarks.landmark[idx]
                    lip_coords.append([lm.x, lm.y, lm.z])
                landmarks_list.append(lip_coords)
            else:
                if landmarks_list:
                    landmarks_list.append(landmarks_list[-1])
                else:
                    landmarks_list.append([[0, 0, 0]] * len(LIP_INDICES))
    
    cap.release()
    
    landmarks = np.array(landmarks_list, dtype=np.float32)
    alignment = parse_align_file(str(align_path))
    
    viseme_labels = []
    for frame_idx in range(len(landmarks)):
        time_ms = (frame_idx / fps) * 1000
        viseme = 0
        for start, end, phoneme, vis_id in alignment:
            if start <= time_ms < end:
                viseme = vis_id
                break
        viseme_labels.append(viseme)
    
    return landmarks, np.array(viseme_labels, dtype=np.int8)

def main():
    input_dir = Path("data/raw/GRID_test")
    output_file = "data/processed/landmarks.h5"
    Path("data/processed").mkdir(exist_ok=True)
    
    video_files = list(input_dir.glob("*/video/mpg_6000/*.mp4"))
    print(f"Found {len(video_files)} videos to process")
    
    successful = 0
    failed = 0
    total_frames = 0
    
    with h5py.File(output_file, 'w') as h5f:
        for video_path in tqdm(video_files, desc="Extracting landmarks"):
            video_id = video_path.stem
            speaker = video_path.parts[-4]
            align_path = input_dir / speaker / "align" / f"{video_id}.align"
            
            try:
                landmarks, viseme_labels = extract_from_video(video_path, align_path)
                
                grp = h5f.create_group(f"{speaker}_{video_id}")
                grp.create_dataset("landmarks", data=landmarks, compression="gzip")
                grp.create_dataset("viseme_labels", data=viseme_labels)
                grp.attrs["video_id"] = f"{speaker}_{video_id}"
                grp.attrs["num_frames"] = len(landmarks)
                
                successful += 1
                total_frames += len(landmarks)
            except Exception as e:
                print(f"\n❌ Error processing {video_path}: {e}")
                failed += 1
    
    print(f"\n✅ Summary:")
    print(f"  Successful: {successful}/{len(video_files)}")
    print(f"  Failed: {failed}")
    print(f"  Total frames: {total_frames}")
    print(f"  Saved to: {output_file}")

if __name__ == "__main__":
    main()

