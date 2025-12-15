import zipfile
import tarfile
import shutil
from pathlib import Path

def extract_grid_downloads():
    """Extract manually downloaded GRID files"""
    
    downloads = Path.home() / "Downloads"
    output_dir = Path("data/raw/GRID")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🔍 Looking for GRID files in Downloads...")
    
    # Find downloaded files
    zip_files = list(downloads.glob("s*.mpg_vcd.zip"))
    tar_files = list(downloads.glob("s*.tar"))
    
    print(f"Found {len(zip_files)} video archives")
    print(f"Found {len(tar_files)} alignment archives")
    
    # Extract video zips
    for zip_file in zip_files:
        speaker = zip_file.stem.split('.')[0]  # Extract 's1' from 's1.mpg_vcd'
        print(f"\n📦 Extracting videos for {speaker}...")
        
        speaker_dir = output_dir / speaker / "video" / "mpg_6000"
        speaker_dir.mkdir(parents=True, exist_ok=True)
        
        with zipfile.ZipFile(zip_file, 'r') as zip_ref:
            # Extract all .mpg files
            members = [m for m in zip_ref.namelist() if m.endswith('.mpg')]
            for i, member in enumerate(members):
                if i % 100 == 0:
                    print(f"  Extracted {i}/{len(members)} videos...")
                zip_ref.extract(member, speaker_dir)
        
        print(f"  ✅ Extracted {len(members)} videos for {speaker}")
    
    # Extract alignment tars
    for tar_file in tar_files:
        speaker = tar_file.stem  # 's1' from 's1.tar'
        print(f"\n📦 Extracting alignments for {speaker}...")
        
        align_dir = output_dir / speaker / "align"
        align_dir.mkdir(parents=True, exist_ok=True)
        
        with tarfile.open(tar_file, 'r') as tar_ref:
            tar_ref.extractall(align_dir)
        
        # Count alignment files
        align_files = list(align_dir.glob("*.align"))
        print(f"  ✅ Extracted {len(align_files)} alignment files for {speaker}")
    
    print("\n" + "="*60)
    print("✅ GRID corpus extraction complete!")
    print(f"📁 Location: {output_dir}")
    print("\nNext step: Run landmark extraction")
    print("  python src/data/extract_landmarks_grid.py")
    print("="*60)

if __name__ == "__main__":
    extract_grid_downloads()
