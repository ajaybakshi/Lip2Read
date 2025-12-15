"""
GRID Corpus Download Script

This script downloads the GRID corpus dataset for academic research purposes.
The GRID corpus is a large multi-speaker audio-visual dataset designed for
lip reading and speech recognition research.

GRID Corpus Information:
- Academic use only
- 34 speakers (s1 to s34)
- Each speaker has 1000 utterances
- Video files: MPEG format at 6000 kbps
- Alignment files: TextGrid format with phoneme alignments

For more information, visit: http://spandh.dcs.shef.ac.uk/gridcorpus/
"""

import argparse
import logging
import time
from pathlib import Path
from typing import List, Tuple

import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm

# Disable SSL warnings for unverified connections
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Try to import Retry from urllib3 (newer versions) or requests.packages.urllib3 (older versions)
try:
    from urllib3.util.retry import Retry
except ImportError:
    from requests.packages.urllib3.util.retry import Retry


# Base URL for GRID corpus
BASE_URL = "http://spandh.dcs.shef.ac.uk/gridcorpus/"

# Number of speakers in GRID corpus
NUM_SPEAKERS = 34

# Number of utterances per speaker
UTTERANCES_PER_SPEAKER = 1000

# Retry configuration
MAX_RETRIES = 3
INITIAL_BACKOFF = 1  # seconds


def create_session(verify_ssl: bool = False) -> requests.Session:
    """
    Create a requests session with SSL verification disabled.
    
    Note: SSL verification is disabled due to limitations of the academic
    GRID corpus server. This is a known issue with the server configuration.
    Use with caution and only for academic research purposes.
    
    Args:
        verify_ssl: Whether to verify SSL certificates (default: False)
        
    Returns:
        Configured requests Session object
    """
    session = requests.Session()
    
    # Configure retry strategy
    retry_strategy = Retry(
        total=MAX_RETRIES,
        backoff_factor=INITIAL_BACKOFF,
        status_forcelist=[429, 500, 502, 503, 504],
    )
    adapter = HTTPAdapter(max_retries=retry_strategy)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    
    # Disable SSL verification if requested
    session.verify = verify_ssl
    
    return session


def setup_logging(log_file: Path) -> logging.Logger:
    """Set up logging to both file and console."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    logger = logging.getLogger("grid_download")
    logger.setLevel(logging.DEBUG)  # Set to DEBUG for detailed error logging
    
    # File handler - log everything including DEBUG
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s'
    )
    file_handler.setFormatter(file_formatter)
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter('%(levelname)s: %(message)s')
    console_handler.setFormatter(console_formatter)
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger


def get_speaker_list(speakers_arg: str) -> List[str]:
    """
    Parse speaker argument and return list of speaker IDs.
    
    Args:
        speakers_arg: Comma-separated speaker IDs or "all"
        
    Returns:
        List of speaker IDs (e.g., ["s1", "s2", ...])
    """
    if speakers_arg.lower() == "all":
        return [f"s{i}" for i in range(1, NUM_SPEAKERS + 1)]
    
    speakers = [s.strip() for s in speakers_arg.split(",")]
    # Validate speaker format
    valid_speakers = []
    for speaker in speakers:
        if speaker.startswith("s") and speaker[1:].isdigit():
            speaker_num = int(speaker[1:])
            if 1 <= speaker_num <= NUM_SPEAKERS:
                valid_speakers.append(speaker)
            else:
                print(f"Warning: Speaker {speaker} is out of range (1-{NUM_SPEAKERS}), skipping")
        else:
            print(f"Warning: Invalid speaker format '{speaker}', skipping")
    
    return valid_speakers


def generate_utterance_list() -> List[str]:
    """
    Generate a small test list of utterance IDs for demonstration.
    
    Note: GRID corpus utterances follow a 6-character naming pattern.
    The actual utterance names are specific to the corpus and should be
    obtained from the corpus documentation. This function returns a small
    test set for initial testing only.
    
    For production use, provide the complete utterance list via --utterances
    CLI argument or check GRID corpus documentation.
    
    Returns:
        Small test list of utterance IDs (for testing only)
    """
    # Small test set - replace with actual GRID corpus utterance list
    # These are example patterns and may not correspond to actual files
    test_utterances = [
        "bbaf2n", "bbaf3s", "bbaf4p", "bbaf5t", "bbaf6k",
        "baaf2n", "baaf3s", "baaf4p", "baaf5t", "baaf6k"
    ]
    return test_utterances


def download_file(
    url: str,
    filepath: Path,
    logger: logging.Logger,
    session: requests.Session,
    max_retries: int = MAX_RETRIES,
    alternative_urls: List[str] = None
) -> Tuple[bool, int]:
    """
    Download a file from URL with retry logic, exponential backoff, and alternative URL fallback.
    
    Args:
        url: Primary URL to download from
        filepath: Local path to save the file
        logger: Logger instance
        session: Requests session object (with SSL verification disabled)
        max_retries: Maximum number of retry attempts per URL
        alternative_urls: List of alternative URLs to try if primary fails
        
    Returns:
        Tuple of (success: bool, file_size: int)
    """
    # Skip if file already exists
    if filepath.exists():
        file_size = filepath.stat().st_size
        logger.debug(f"File already exists, skipping: {filepath}")
        return True, file_size
    
    # Create parent directory if it doesn't exist
    filepath.parent.mkdir(parents=True, exist_ok=True)
    
    # Try primary URL first, then alternatives
    urls_to_try = [url]
    if alternative_urls:
        urls_to_try.extend(alternative_urls)
    
    for url_to_try in urls_to_try:
        logger.debug(f"Attempting to download from: {url_to_try}")
        
        for attempt in range(max_retries):
            try:
                logger.debug(
                    f"Download attempt {attempt + 1}/{max_retries} for URL: {url_to_try}"
                )
                
                response = session.get(url_to_try, stream=True, timeout=30, verify=False)
                response.raise_for_status()
                
                # Download file
                total_size = int(response.headers.get('content-length', 0))
                file_size = 0
                
                logger.debug(
                    f"Successfully connected to {url_to_try}, "
                    f"content-length: {total_size} bytes"
                )
                
                with open(filepath, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            file_size += len(chunk)
                
                logger.info(f"Successfully downloaded: {filepath.name} ({file_size} bytes) from {url_to_try}")
                return True, file_size
                
            except requests.exceptions.HTTPError as e:
                status_code = e.response.status_code if e.response else "unknown"
                logger.warning(
                    f"HTTP error {status_code} for URL: {url_to_try} "
                    f"(attempt {attempt + 1}/{max_retries})"
                )
                logger.debug(f"HTTP error details: {str(e)}")
                
                if status_code == 404:
                    logger.debug(f"File not found (404) at URL: {url_to_try}")
                    # Try next alternative URL if available
                    break
                elif status_code == 403:
                    logger.warning(f"Access forbidden (403) at URL: {url_to_try}")
                    # Try next alternative URL if available
                    break
                else:
                    # For other HTTP errors, retry with backoff
                    if attempt < max_retries - 1:
                        wait_time = INITIAL_BACKOFF * (2 ** attempt)
                        logger.debug(f"Retrying in {wait_time} seconds...")
                        time.sleep(wait_time)
                    else:
                        # Try next alternative URL if available
                        break
                        
            except requests.exceptions.Timeout:
                logger.warning(
                    f"Timeout for URL: {url_to_try} "
                    f"(attempt {attempt + 1}/{max_retries})"
                )
                if attempt < max_retries - 1:
                    wait_time = INITIAL_BACKOFF * (2 ** attempt)
                    logger.debug(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    # Try next alternative URL if available
                    break
                    
            except requests.exceptions.SSLError as e:
                logger.warning(
                    f"SSL error for URL: {url_to_try} "
                    f"(attempt {attempt + 1}/{max_retries}): {str(e)}"
                )
                # SSL errors shouldn't happen with verify=False, but log anyway
                if attempt < max_retries - 1:
                    wait_time = INITIAL_BACKOFF * (2 ** attempt)
                    time.sleep(wait_time)
                else:
                    break
                    
            except requests.exceptions.RequestException as e:
                logger.warning(
                    f"Request error for URL: {url_to_try} "
                    f"(attempt {attempt + 1}/{max_retries}): {str(e)}"
                )
                logger.debug(f"Request exception type: {type(e).__name__}")
                if attempt < max_retries - 1:
                    wait_time = INITIAL_BACKOFF * (2 ** attempt)
                    logger.debug(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    # Try next alternative URL if available
                    break
    
    # All URLs and retries failed
    logger.error(
        f"Failed to download {filepath.name} after trying {len(urls_to_try)} URL(s) "
        f"with {max_retries} attempts each. URLs attempted: {urls_to_try}"
    )
    return False, 0


def download_speaker_data(
    speaker: str,
    base_dir: Path,
    utterances: List[str],
    logger: logging.Logger,
    session: requests.Session
) -> Tuple[int, int, int]:
    """
    Download all files for a single speaker.
    
    Args:
        speaker: Speaker ID (e.g., "s1")
        base_dir: Base directory for downloads
        utterances: List of utterance IDs
        logger: Logger instance
        session: Requests session object
        
    Returns:
        Tuple of (total_files, successful_downloads, failed_downloads, total_size)
    """
    speaker_dir = base_dir / speaker
    successful = 0
    failed = 0
    total_size = 0
    
    # Download video files
    video_dir = speaker_dir / "video" / "mpg_6000"
    video_dir.mkdir(parents=True, exist_ok=True)
    
    # Download alignment files
    align_dir = speaker_dir / "align"
    align_dir.mkdir(parents=True, exist_ok=True)
    
    files_to_download = []
    
    # Prepare list of files to download
    for utterance in utterances:
        # Video file - primary URL with /mpg_6000/ subdirectory
        video_url_primary = f"{BASE_URL}{speaker}/video/mpg_6000/{utterance}.mpg"
        # Alternative URL without /mpg_6000/ subdirectory
        video_url_alt = f"{BASE_URL}{speaker}/video/{utterance}.mpg"
        video_path = video_dir / f"{utterance}.mpg"
        files_to_download.append((
            video_url_primary,
            video_path,
            "video",
            [video_url_alt]  # Alternative URLs to try
        ))
        
        # Alignment file (usually only one format)
        align_url = f"{BASE_URL}{speaker}/align/{utterance}.align"
        align_path = align_dir / f"{utterance}.align"
        files_to_download.append((
            align_url,
            align_path,
            "align",
            []  # No alternatives for alignment files
        ))
    
    # Download files with progress bar
    with tqdm(total=len(files_to_download), desc=f"Downloading {speaker}") as pbar:
        for url, filepath, file_type, alt_urls in files_to_download:
            # Check if file already exists
            if filepath.exists():
                file_size = filepath.stat().st_size
                total_size += file_size
                successful += 1
                pbar.update(1)
                continue
            
            logger.debug(f"Downloading {file_type} file: {filepath.name}")
            success, file_size = download_file(
                url, filepath, logger, session, alternative_urls=alt_urls
            )
            
            if success:
                successful += 1
                total_size += file_size
            else:
                failed += 1
                # Remove partial file if download failed
                if filepath.exists():
                    filepath.unlink()
            
            pbar.update(1)
    
    return len(files_to_download), successful, failed, total_size


def format_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if size_bytes < 1024.0:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024.0
    return f"{size_bytes:.2f} PB"


def main():
    """Main function to run the download script."""
    parser = argparse.ArgumentParser(
        description="Download GRID corpus videos and alignment files"
    )
    parser.add_argument(
        "--speakers",
        type=str,
        default="s1,s2",
        help='Comma-separated speaker IDs (e.g., "s1,s2,s3") or "all" for all speakers (default: s1,s2)'
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/raw/GRID",
        help="Output directory for downloaded files (default: data/raw/GRID)"
    )
    parser.add_argument(
        "--utterances",
        type=str,
        default=None,
        help='Comma-separated list of utterance IDs (e.g., "bbaf2n,bbaf3s,bbaf4p"). '
             'Required - check GRID corpus documentation for complete list of 1000 utterances per speaker.'
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="Test mode: download only 5 videos to verify connection works"
    )
    
    args = parser.parse_args()
    
    # Set up paths
    project_root = Path(__file__).parent.parent.parent
    output_dir = project_root / args.output_dir
    log_file = project_root / "outputs" / "logs" / "grid_download.log"
    
    # Set up logging
    logger = setup_logging(log_file)
    
    # Create session with SSL verification disabled
    logger.warning(
        "SSL verification is disabled due to limitations of the academic GRID corpus server. "
        "This is a known issue with the server configuration. Use only for academic research purposes."
    )
    session = create_session(verify_ssl=False)
    
    logger.info("=" * 60)
    logger.info("GRID Corpus Download Script")
    logger.info("=" * 60)
    
    # Parse speakers
    speakers = get_speaker_list(args.speakers)
    if not speakers:
        logger.error("No valid speakers specified. Exiting.")
        return
    
    logger.info(f"Downloading data for {len(speakers)} speaker(s): {', '.join(speakers)}")
    
    # Parse utterances
    if args.utterances:
        utterances = [u.strip() for u in args.utterances.split(",")]
        logger.info(f"Using provided utterance list: {len(utterances)} utterances")
    else:
        utterances = generate_utterance_list()
        logger.warning(
            f"Using test utterance list ({len(utterances)} utterances). "
            "For complete corpus download, provide --utterances with full list of 1000 utterances per speaker."
        )
    
    # Test mode: limit to 5 utterances
    if args.test:
        utterances = utterances[:5]
        logger.info("TEST MODE: Limiting to 5 utterances for connection verification")
    
    logger.info(f"Downloading {len(utterances)} utterances per speaker")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Log file: {log_file}")
    logger.info(f"Base URL: {BASE_URL}")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Download statistics
    total_files = 0
    total_successful = 0
    total_failed = 0
    total_size = 0
    
    # Download data for each speaker
    for speaker in speakers:
        logger.info(f"\n{'=' * 60}")
        logger.info(f"Processing speaker: {speaker}")
        logger.info(f"{'=' * 60}")
        
        files, successful, failed, size = download_speaker_data(
            speaker, output_dir, utterances, logger, session
        )
        
        total_files += files
        total_successful += successful
        total_failed += failed
        total_size += size
        
        logger.info(f"Speaker {speaker} summary:")
        logger.info(f"  Total files: {files}")
        logger.info(f"  Successful: {successful}")
        logger.info(f"  Failed: {failed}")
        logger.info(f"  Size: {format_size(size)}")
    
    # Print final summary
    logger.info(f"\n{'=' * 60}")
    logger.info("DOWNLOAD SUMMARY")
    logger.info(f"{'=' * 60}")
    logger.info(f"Total files: {total_files}")
    logger.info(f"Successful downloads: {total_successful}")
    logger.info(f"Failed downloads: {total_failed}")
    logger.info(f"Total size: {format_size(total_size)}")
    logger.info(f"Success rate: {(total_successful / total_files * 100):.2f}%")
    logger.info(f"\nLog file saved to: {log_file}")
    
    if total_failed > 0:
        logger.warning(f"\nWarning: {total_failed} files failed to download. Check log for details.")


if __name__ == "__main__":
    main()

