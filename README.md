# Project for EE P 596: Practical Introduction to Deep Learning Applications and Theory
# Project Title: Enhancing Citizen Science Monitoring of Migratory Roosts using Deep Learning and Computer Vision

the data and checkpoints are in LFS so initial cloning might take time to download these from git lfs.

Recommend cloning it on an env where you have GPU since these large models require compute to run and the code supports gpu running


## Project Overview

### Purpose & Motivation
Vaux's Swifts are small migratory birds that roost in large communal roosting sites during their migration. The chimney at the Courtenay Museum in British Columbia is one such roost.

Monitoring their populations is critical for various reasons - phenology, migration pattern studies, observiing climate change impact on migration, conservation efforts of roosts, and so on. However, current methods present significant challenges:

- **Manual Counting Limitations**: Citizen science projects currently rely on volunteers to manually count thousands of birds entering roosts at dusk - a process that is slow, error-prone, fatiguing, and inconsistent
- **Extreme Scale**: Some roosts exceed 20,000 birds entering in just minutes, making accurate human counting nearly impossible
- **Technical Challenges**: No existing automated method reliably handles the dense, fast, occlusion-heavy bird movement in varying light conditions

This project addresses these challenges by developing an automated computer vision based deep learning inference pipeline that accurately counts birds entering the chimney roosts, providing consistent, reproducible observer-bias free data for supporting conservation monitoring.

[Data used for inference is the footage recorded by a mounted camera on the museum](https://www.youtubeeducation.com/watch?v=mkquDCpPD9c)

### Project Goals & Relevance

This automated counting system aims to:

- **Enable Long-term Monitoring**: Provide ecologists with consistent data to track population changes over time
- **Support Climate Research**: Monitor phenology and climate change-driven shifts in arrival, migration, and departure patterns
- **Inform Conservation Decisions**: Generate data to support preservation of critical roosting sites (e.g., old chimneys)
- **Improve Scientific Reproducibility**: Reduce observer bias and ensure consistent methodology across different sites and observers
- **Create a Generalizable Framework**: Develop an approach that can be adapted for other species and broader AI-for-conservation applications

The system combines state-of-the-art computer vision models (YOLOv11 for detection, SAM2 for segmentation) with a custom tracking algorithm specifically optimized for the unique challenges of counting birds entering vertical chimney structures at high density.

## Repository Structure

```

├── README.md               # This file
├── requirements.txt        # Python dependencies
├── src/
│   ├── main.py             # Main pipeline entry point
│   ├── config.py           # Configuration parameters
│   ├── model.py            # Utilities for model inference
│   ├── tracker.py          # Multi-bird tracking algorithm
│   ├── utils.py            # Helper functions
├── data/                   # Input videos (populated on run)
├── checkpoints/            # Pre-trained model weights (Git LFS)
│   └── yolo11x.pt          # YOLOv11 model (pretrained)
│   └── sam2_b.pt           # SAM2 model (pretrained)
├── demo/                   # Demo scripts
│   └── demo.ipynb          # Interactive Colab demo notebook

└── results/                # Output videos and JSON files
```

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (strongly recommended for real-time processing). Colab is sufficient if the demo notebook is being used to evaluate this.

### Evaluation steps: How to Run

#### Google Colab (Recommended for Easy GPU Access)

1. **Open the Demo Notebook**:
   - Navigate to [Google Colab](https://colab.research.google.com)
   - Click "File" → "Open notebook"
   - Select the "GitHub" tab
   - Paste this repository URL
   - From the dropdown list of notebooks, select `demo.ipynb`
   - Go to "Runtime" → "Change runtime type"
   - Select "GPU" under Hardware accelerator (T4)
   - Click "Save"
   - Run the notebook.

![Upload to Google Colab this way](colab.png)

**Note**: The repository uses Git LFS for model weights. The pre-trained YOLO and SAM model (`checkpoints/yolo11x.pt` and `checkpoints/sam2_b.pt`) will be automatically downloaded during cloning.

- The notebook will automatically:
    - Clone the repository to the Colab workspace
    - Install all dependencies
    - Download pre-trained models from Git LFS
    - Run the demo on a test video segment (you can change the starting and ending parameters in the notebook.)

Currently, the results for 5 segments on which manual annotation has been done can be viewed by looking at the processing logs in the repository's notebook. Two of those segments have visual results (output video and JSON file with frame-by-frame analysis) that can be viewed.

#### Running `main.py` manually

`python src/main.py --start MM:SS --end MM:SS`

### Dependencies

All of the required dependencies have been captured in `requirements.txt`. The demo notebook already downloads all dependencies for you. If you want to set it up locally, you can create a virtual env:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

and then, run

```bash
pip install -r requirements.txt
```

Configurations can be tweaked in `config.py` - it currently has the latest configurations that provided best counting metrics on my test set.

## Expected Output

### Primary Outputs

1. **Annotated Video** (`results/output_*.mp4`):
   - Real-time bird detection boxes and segmentation masks
   - ROI (Region of Interest) boundary highlighting the chimney area
   - Running count of birds that have entered
   - Individual track IDs for each detected bird and its segmentation masks can be visualised.
   - Entry points marked with colored dots
   - Frame-by-frame statistics overlay

2. **JSON Results** (`results/results_*.json`):

It will look like the following:

```json
{
  "summary": {
    "video_file": "test_segment.mp4",
    "total_frames_processed": 330,
    "total_birds_counted": 47,
    "validation_enabled": true,
    "validation_stats": {
      "validated_real": 47,
      "rejected_false": 3
    }
  },
  "frame_by_frame": [...],
  "roi_polygon": [[580, 550], [780, 550], ...]
}
```

### Reference Results

Example outputs from our test segments can be found in the `results/` directory after running the demo.

## Pre-trained Model Weights

Pre-trained models are stored in the `checkpoints/` directory using Git LFS:

- **YOLOv11x** (`checkpoints/yolo11x.pt`): 
  - Size: ~137MB
  - Automatically downloaded via Git LFS during repository cloning
  - Trained on COCO dataset, optimized for bird detection
  - If needed manually: Download from [Ultralytics](https://github.com/ultralytics/assets/releases/)

- **SAM2** (`checkpoints/sam2_b.pt`): 
  - Size: ~155MB
  - Automatically downloaded via Git LFS during repository cloning
  - Released by Meta
  - If needed manually: Download from [Ultralytics](https://github.com/ultralytics/assets/releases/)

**Important Note**: Thresholds and validation parameters have been fine-tuned for optimal performance on Vaux's Swift data. Results may vary slightly from initial presentations due to these improvements.

## Acknowledgments

This project was developed for wildlife conservation research and would not have been possible without:

### Contributors & Collaborators
- **Apryle Craig** - Environmental Sciences, University of Washington - Domain expertise, project guidance and providing validation data
- **Aravindh Manavalan** and **Bill Baxter** - Technical development, optimization, testing, feedback contributions  

### Data & Resources
- **Vaux's Happening** - Citizen science organization providing reference videos and ground truth counts
- **Environmental Sciences Department, UW** - Research support and conservation context

### Technologies & Libraries
- **[Ultralytics YOLOv11](https://github.com/ultralytics/ultralytics)** - State-of-the-art object detection
- **[Segment Anything Model 2 (SAM2)](https://github.com/facebookresearch/segment-anything-2)** - Advanced segmentation
- **[OpenCV](https://opencv.org/)** - Video processing and visualization
- **[PyTorch](https://pytorch.org/)** - Deep learning framework