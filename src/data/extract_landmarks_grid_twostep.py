import cv2
import h5py
import numpy as np
import mediapipe as mp
from pathlib import Path
from tqdm import tqdm
import sys
import shutil

sys.path.append('src')
from utils.grid_word_to_viseme import parse_grid_align_file as parse_align_file

mp_face_mesh = mp.solutions.face_mesh

LIP_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
               308, 324, 318, 402, 317, 14, 87, 178, 88, 95,
               78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
               321, 375, 291, 61, 146, 91, 181, 84, 17]

def extract_from_video(video_path, align_path):
    """Extract lip landmarks and viseme labels from a video."""
    
    # Step 1: Extract frames as JPGs
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    
    temp_dir = Path("temp_frames_extraction")
    temp_dir.mkdir(exist_ok=True)
    
    frame_paths = []
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_path = temp_dir / f"frame_{frame_idx:04d}.jpg"
        cv2.imwrite(str(frame_path), frame)
        frame_paths.append(frame_path)
        frame_idx += 1
    
    cap.release()
    
    if len(frame_paths) == 0:
        shutil.rmtree(temp_dir, ignore_errors=True)
        return None, None
    
    # Step 2: Process saved JPG frames
    landmarks_list = []
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as face_mesh:
        for frame_path in frame_paths:
            frame = cv2.imread(str(frame_path))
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
                # If no face detected, reuse last good frame or use zeros
                if landmarks_list:
                    landmarks_list.append(landmarks_list[-1])
                else:
                    landmarks_list.append([[0, 0, 0]] * len(LIP_INDICES))
    
    # Cleanup temp frames
    shutil.rmtree(temp_dir, ignore_errors=True)
    
    if len(landmarks_list) == 0:
        return None, None
    
    landmarks = np.array(landmarks_list, dtype=np.float32)
    
    # Step 3: Parse alignment file and create viseme labels
    try:
        alignment = parse_align_file(str(align_path))
    except Exception as e:
        print(f"Failed to parse {align_path}: {e}")
        return None, None
    
    # Map frame timestamps to visemes
    viseme_labels = []
    for frame_idx in range(len(landmarks)):
        time_ms = (frame_idx / fps) * 1000
        viseme = 0  # Default to silence
        for start, end, word, vis_id in alignment:
            if start <= time_ms <= end:
                viseme = vis_id
                break
        viseme_labels.append(viseme)
    
    return landmarks, np.array(viseme_labels, dtype=np.int8)


def main():
    input_dir = Path("data/raw/GRID")
    output_file = "data/processed/landmarks_grid.h5"
    
    Path("data/processed").mkdir(exist_ok=True)
    
    # Find all video files
    video_files = []
    for speaker_dir in input_dir.glob("s*"):
        if speaker_dir.is_dir():
            vids = list(speaker_dir.glob("video/mpg_6000/*.mpg"))
            video_files.extend(vids)
    
    print(f"Found {len(video_files)} GRID videos to process")
    print("Using two-step extraction (frames -> JPG -> process)")
    print("This will take ~30-60 minutes...")
    
    successful = 0
    failed = 0
    total_frames = 0
    
    with h5py.File(output_file, 'w') as h5f:
        for video_path in tqdm(video_files, desc="Extracting landmarks"):
            video_id = video_path.stem
            speaker = video_path.parts[-4]
            
            align_path = input_dir / speaker / "align" / f"{video_id}.align"
            
            if not align_path.exists():
                failed += 1
                continue
            
            try:
                landmarks, viseme_labels = extract_from_video(video_path, align_path)
                
                if landmarks is None:
                    failed += 1
                    continue
                
                # Save to HDF5
                grp = h5f.create_group(f"{speaker}_{video_id}")
                grp.create_dataset("landmarks", data=landmarks, compression="gzip")
                grp.create_dataset("viseme_labels", data=viseme_labels)
                grp.attrs["video_id"] = f"{speaker}_{video_id}"
                grp.attrs["num_frames"] = len(landmarks)
                
                successful += 1
                total_frames += len(landmarks)
                
            except Exception as e:
                print(f"\nError processing {video_path}: {e}")
                failed += 1
    
    print(f"\n✅ Summary:")
    print(f"  Successful: {successful}/{len(video_files)}")
    print(f"  Failed: {failed}")
    print(f"  Total frames: {total_frames}")
    print(f"  Saved to: {output_file}")


if __name__ == "__main__":
    main()
