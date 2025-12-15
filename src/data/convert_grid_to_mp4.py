import subprocess
from pathlib import Path
from tqdm import tqdm

input_dir = Path("data/raw/GRID")
output_dir = Path("data/raw/GRID_mp4")

video_files = []
for speaker_dir in input_dir.glob("s*"):
    if speaker_dir.is_dir():
        vids = list(speaker_dir.glob("video/mpg_6000/*.mpg"))
        video_files.extend(vids)

print(f"Converting {len(video_files)} videos to MP4...")
print("This will take 10-15 minutes...")

successful = 0
failed = 0

for video_path in tqdm(video_files, desc="Converting"):
    speaker = video_path.parts[-4]
    video_id = video_path.stem
    
    output_path = output_dir / speaker / "video" / "mpg_6000" / f"{video_id}.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        cmd = [
            'ffmpeg', '-i', str(video_path),
            '-c:v', 'libx264', '-preset', 'ultrafast',
            '-y', str(output_path)
        ]
        
        result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        
        if result.returncode == 0:
            successful += 1
        else:
            failed += 1
    except:
        failed += 1

print(f"\n✅ Summary:")
print(f"  Successful: {successful}")
print(f"  Failed: {failed}")
print(f"  Output: {output_dir}")
