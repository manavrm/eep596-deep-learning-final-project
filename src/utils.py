import subprocess
import yt_dlp
import os

def time_str_to_seconds(time_str):
    """Convert MM:SS format to seconds for yt-dlp"""
    if ':' in time_str:
        parts = time_str.split(':')
        if len(parts) == 2:
            minutes, seconds = parts
            return int(minutes) * 60 + int(seconds)
        elif len(parts) == 3:
            hours, minutes, seconds = parts
            return int(hours) * 3600 + int(minutes) * 60 + int(seconds)
    return int(time_str)

def time_str_to_filename(time_str):
    """Convert MM:SS to filename-safe format"""
    return time_str.replace(':', '-')

def precise_trim(input_path, output_path, start, end):
    """Precise video trimming using ffmpeg for frame accuracy"""
    duration = end - start
    print(f"✂️  Trimming {input_path} from {start}s to {end}s into {output_path}")
    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ss", str(start),
        "-t", str(duration),
        "-c:v", 
        "libx264",
        "-an",
        output_path
    ]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode == 0:
        print("Precise trim complete!")
        return True
    else:
        print(f"ffmpeg trimming failed:\n{result.stderr.decode()}")
        return False

def download_video(url, filename, start=None, end=None):
    """Integrated video download using yt-dlp with optional precise trimming"""
    # Download to a temporary file if segmenting
    temp_filename = filename
    if start is not None and end is not None:
        temp_filename = filename.replace('.mp4', '_raw.mp4')

    if os.path.exists(filename) and os.path.getsize(filename) > 0:
        print(f"File '{filename}' already exists and is non-empty. Skipping download.")
        return True

    ydl_opts = {
        "outtmpl": temp_filename,
        "format": "bestvideo[height<=720][ext=mp4]/bestvideo[height<=720]/best",
        "merge_output_format": "mp4",
        "quiet": False,
        "noplaylist": True,
    }

    # Use cookies if found in data/
    cookies_path = os.path.join(f"data", "cookies.txt")
    if os.path.exists(cookies_path):
        print(f"Using cookies from '{cookies_path}'")
        ydl_opts["cookies"] = cookies_path

    print(f"Downloading video from {url} to {temp_filename}")
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
            print("Download complete!")
    except Exception as e:
        print(f"Download failed:\n{e}")
        return False

    # If segment requested, trim with ffmpeg for frame accuracy
    if start is not None and end is not None:
        success = precise_trim(temp_filename, filename, start, end)
        if temp_filename != filename and os.path.exists(temp_filename):
            os.remove(temp_filename)
        return success

    return True

def download_video_segment_unique(video_url, start_time, end_time, segment_name):
    """Download video segment with caching - only downloads if file doesn't exist"""
    start_sec = time_str_to_seconds(start_time)
    end_sec = time_str_to_seconds(end_time)

    # Create unique filename
    start_filename = time_str_to_filename(start_time)
    end_filename = time_str_to_filename(end_time)
    unique_filename = f"downloaded_video_{start_filename}_to_{end_filename}.mp4"
    unique_path = f"data/{unique_filename}"

    if os.path.exists(unique_path) and os.path.getsize(unique_path) > 0:
        print(f"Using existing file: {unique_filename}")
        return unique_path, unique_filename

    print(f"Downloading segment '{segment_name}': {start_time} to {end_time}")
    print(f"   Time range: {start_sec}s to {end_sec}s")
    print(f"   Saving as: {unique_filename}")

    # Ensure the data directory exists
    os.makedirs(f"data", exist_ok=True)

    # Use integrated download function instead of external script
    success = download_video(video_url, unique_path, start_sec, end_sec)

    if success and os.path.exists(unique_path):
        print(f"Video saved as: {unique_filename}")
        return unique_path, unique_filename
    else:
        print(f"Failed to download video segment")
        return None, None