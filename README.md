# Pose Editor: An Intuitive Tool for Human Pose Keypoint Refinement

Pose Editor is a user-friendly application for editing and refining human pose keypoint data, which bridges the gap between automated pose detection and human refinement, allowing users to manually adjust AI-tracked keypoints that may be imprecise or incorrect. This versatile tool allows researchers, animators, and motion analysts to precisely correct and improve keypoints recognized by human pose estimation algorithms such as MediaPipe, OpenPose, etc.

## Key Features

- **Easy Video Navigation**: Browse through video frames with intuitive playback controls.
- **Interactive Pose Editing**: Click and drag keypoints directly on the video frame.
- **Black and White Toggle**: Switch between color and grayscale modes for better visibility.
- **Precise Coordinate Control**: Manually enter exact coordinates for perfect positioning.
- **Dynamic Zoom**: Zoom in for detailed edits and zoom out for full context.
- **Simple File Management**: Load videos, import existing pose data, and save your edited work with ease.

## Perfect For

- Motion analysis researchers
- Physical therapy assessment
- Sports performance analysis
- Computer vision dataset preparation

## Requirements
```bash
python=3.13
PyQt5>=5.15.9
opencv-python>=4.11.0
pandas>=1.3.0
numpy>=1.26.4
matplotlib>=3.10.1
mediapipe>=0.10.21
```

- **Operating system:** tested on Windows 11. The dependencies are also available for macOS and Linux, but these have not been tested.
- **Hardware:** a standard laptop or desktop computer. No GPU is required (MediaPipe runs on the CPU).
- **Most recently tested with:** Python 3.13.9, PyQt5 5.15.11, opencv-python 4.13.0, pandas 3.0.2, numpy 2.4.4, matplotlib 3.10.9, mediapipe 0.10.33.
- **Internet connection:** needed the first time each MediaPipe model (lite, full or heavy) is used, because the model file is downloaded then.
- **OpenPose** is not included. To edit OpenPose keypoints, run OpenPose separately and convert its output (see [OpenPose Format](#openpose-format)). Our paper used OpenPose v1.7.0 (BODY_25 model) and MediaPipe v0.10.21.

## Installation

### Quick Start

1. Download the ZIP file from the GitHub repository and extract it.
2. (Conditional:) [Install Python](https://www.python.org/downloads/) if you don’t have it yet.
3. Open a terminal (or Command Prompt) inside the extracted folder.
4. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the application:
   ```bash
   python pose_annotator.py
   ```

### Using Conda (Recommended)

1. Open your Anaconda Prompt.
2. Create or activate a conda environment:
   ```bash
   conda create -n pose-editor python=3.13
   conda activate pose-editor
   ```
3. Clone or download the repository and navigate into it:
   ```bash
   git clone https://github.com/JeffZC/pose-editor.git
   cd pose-editor
   ```
4. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
5. Run the application:
   ```bash
   python pose_annotator.py
   ```

## OpenPose Format

If you have OpenPose output in its native JSON format, use the included helper tool to convert it into our RR21-compatible CSV format for optimal results.
   ```bash
   python json_to_rr21_csv_gui.py
   ```

Select the folder with the OpenPose JSON files (one file per frame) and a name for the CSV file. If a frame contains more than one person, the first detected person is used.

## Supported Keypoint Formats

| Keypoint file | Columns | How to load |
|---|---|---|
| OpenPose BODY_25 JSON (one file per frame) | - | Convert to CSV with `json_to_rr21_csv_gui.py` (see above), then **Load Pose (from csv)** |
| OpenPose BODY_25 CSV | 50: x, y of the 25 keypoints in BODY_25 order | **Load Pose (from csv)** |
| MediaPipe Pose CSV | 66: x, y of the 33 landmarks in MediaPipe order | **Load Pose (from csv)**, or run MediaPipe in the GUI with **Run Pose** |
| RR21 CSV | 42: x, y of the 21 RR21 keypoints | **Load Pose (from csv)** |

- **One row per video frame**, with a header row and no index column. Provide x and y only (no confidence columns).
- **RR21:** all keypoint files are converted to RR21, the 21 keypoints shared by OpenPose and MediaPipe: NOSE, LEFT_EYE, RIGHT_EYE, LEFT_EAR, RIGHT_EAR, LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST, LEFT_HIP, RIGHT_HIP, LEFT_KNEE, RIGHT_KNEE, LEFT_ANKLE, RIGHT_ANKLE, LEFT_HEEL, RIGHT_HEEL, LEFT_FOOT, RIGHT_FOOT. Columns are named by keypoint (e.g., `LEFT_ANKLE_X`, `LEFT_ANKLE_Y`).
- **Coordinates** are in pixels of the video frame, with the origin (0, 0) at the top-left corner (x to the right, y downward). Keypoints in a loaded file must already be in pixels of the loaded video; MediaPipe keypoints detected in the GUI are converted to pixels automatically.
- **Missing keypoints** are stored as (0, 0), following the OpenPose convention, and can be corrected in the editor. Treat (0, 0) as missing in later analyses.
- **Frame count:** if the file has a different number of rows than the video has frames, the GUI asks whether to load it anyway; extra rows are dropped and missing rows are filled with (0, 0).
- **One person per video** is assumed.
- **Output:** **Save Poses (to csv)** saves the edited keypoints in RR21 format (42 columns: x, y of the 21 RR21 keypoints in the order above), one row per video frame.

## Tutorial

1. Start the editor with `python pose_annotator.py`, click **Load Video** (Video Controls) and select a video.
2. Get the keypoints, either:
   - click **Load Pose (from csv)** (Pose Options) and select a keypoint file (see [Supported Keypoint Formats](#supported-keypoint-formats)), or
   - choose the **Mode** (see [Pose Detection Modes](#pose-detection-modes)), **Model** and **Confidence**, and click **Run Pose** to run MediaPipe.
3. Move through the video with the play button, the frame slider or the ← / → buttons. The plots show the x and y coordinates of the selected keypoint and the left and right ankle angles across frames; use them to find frames with mis-tracked or missing keypoints, and click a plot to go to that frame.
4. Select a keypoint by clicking it on the video or choosing it from **Select Keypoint** (Keypoint Operations). Drag it to the correct location, or type the **X Coordinate** and **Y Coordinate** and click **Update Coordinates**. Right click to deselect. **Zoom In (+)**, **Zoom Out (-)**, **Toggle Black and White** and **Rotate View (90°)** can help you see the body landmarks.
5. Use **Undo** and **Redo** (Ctrl+Z and Ctrl+Y) under Edit History to reverse or reapply edits (up to the 50 most recent).
6. Click **Save Poses (to csv)** to save the edited keypoints in RR21 format.

## Controls

- Left click to select points.
- Drag to move selected points.
- Right click to deselect points.
- Use +/- buttons to zoom in/out.
- Use arrow buttons or slider for frame navigation.

## Pose Detection Modes

When using the built-in MediaPipe pose detection, the mode dropdown gives you three options:

- **Current Frame**: Runs pose detection only on the frame you are currently viewing. Choose this when you only need to fix the current frame or want to test detection before processing more of the video.
- **All Frames**: Processes the full video frame by frame, with each frame detected independently. Choose this when the movement pattern is atypical and **Entire Video** creates lagging or leading behavior in the tracked pose.
- **Entire Video**: Processes the full video using MediaPipe video mode, which uses temporal context across frames. This is the recommended default for most videos and should usually be the first mode you try.

## Contact

For questions or bug reports, please open an issue on GitHub or email Zechen Yang (zechen.yang.dartmouth@gmail.com).
