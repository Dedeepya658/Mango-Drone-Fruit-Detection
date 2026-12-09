# AI-Based Autonomous Drone Simulation for Ripened Fruit Detection

## Project Overview

The **AI-Based Autonomous Drone Simulation for Ripened Fruit Detection** is a software-based platform designed to support intelligent fruit harvesting using computer vision, deep learning, and drone simulation.

The system processes orchard images to detect mangoes, classify their ripeness stages, select suitable fruits for harvesting, and plan a drone visiting route.

The project integrates mango detection, ripeness classification, harvest planning, drone path planning, and mission simulation into a single workflow. A Streamlit interface provides visualizations of detection results, statistics, and simulated harvesting routes.

This project focuses on software simulation and decision support. A physical drone is not required.

## Objectives

- Detect mangoes in orchard images using deep learning.
- Classify detected mangoes according to their ripeness.
- Select suitable mangoes for harvesting.
- Generate a visiting sequence for selected harvest targets.
- Simulate drone movement through the orchard.
- Estimate travel time and total mission duration.
- Visualize detection results, harvest decisions, and drone routes.

## System Architecture

The architecture illustrates the complete workflow of the project, including datasets, trained models, processing pipeline, mission estimates, data storage, and the output interface.

![Mango Drone Project Architecture](project_architecture.png)

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8 | Mango object detection |
| CNN / ResNet | Ripeness classification, as represented in the architecture |
| PyTorch | Deep learning framework |
| OpenCV | Image processing |
| Streamlit | Interactive application interface |
| NumPy | Numerical operations |
| Pandas | Data handling and analysis |

## Datasets

The project uses three types of datasets.

### Mango Detection Dataset

Used to train and evaluate the mango object detection model.

The detection model identifies mangoes in orchard images and generates bounding boxes with confidence scores.

### Mango Ripeness Dataset

Used for ripeness classification.

The classification stage identifies the maturity of detected mangoes based on the trained classification model.

### Orchard Dataset

Used to test the detection and harvesting workflow in orchard environments.

The orchard images provide input for the integrated detection, harvest selection, and drone simulation pipeline.

**Note:** Dataset files are not included in this repository. Dataset paths must be configured locally before running the project.

## Processing Pipeline

### 1. Input Image

The user uploads an orchard image through the application interface.

The image is passed to the processing pipeline for mango detection and analysis.

### 2. Mango Detection

The YOLOv8 object detection model identifies mangoes in the orchard image.

The detection stage generates:

- Mango bounding boxes
- Detection confidence scores
- Fruit locations

### 3. Ripeness Classification

Each detected mango is passed to the ripeness classification stage.

The system classifies mangoes into ripeness categories represented in the project:

- Unripe
- Early ripe
- Partially ripe
- Ripe

### 4. Harvest Selection

The harvest selection module applies ripeness and confidence criteria to identify suitable mangoes for harvesting.

Selected mangoes become candidate harvest targets for the drone simulation.

### 5. Route Planning

The drone path planner generates a visiting sequence between selected mangoes.

The route connects the drone's starting position with the selected harvest targets.

### 6. Drone Mission Simulation

The mission simulation module represents the planned drone movement through the orchard.

The simulation visualizes the route and estimates travel time and total mission duration.

### 7. Dashboard and Results

The Streamlit interface displays the outputs of the processing pipeline, including:

- Annotated orchard images
- Mango detection results
- Ripeness statistics
- Harvest selection results
- Simulated drone route
- Mission time estimates

## Model Evaluation

The mango detector was evaluated using the detector evaluation pipeline.

### Detection Metrics

| Metric | Score |
|---|---:|
| Precision | 97.4% |
| Recall | 93.6% |
| mAP@50 | 97.7% |
| mAP@50–95 | 87.0% |

### Evaluation Results

The detector achieved a precision of 97.4% and a recall of 93.6%. The mAP@50 score was 97.7%, while mAP@50–95 was 87.0%.

These results indicate good mango detection performance on the evaluated dataset.

The metrics represent the object detection model and should not be interpreted as the evaluation scores of the complete drone harvesting system or the ripeness classifier.

### Detector Evaluation Visualization

![Detector Evaluation](detector_evaluation.png.png)

## Sample Results

### Drone Harvest Route Simulation

The following image demonstrates mango detection, ripeness stages, harvest targets, and the planned drone route.

![Drone Harvest Route Simulation](drone_harvest_route.png.jpg)

## Main Modules

| Module | Description |
|---|---|
| Mango Detection | Detects mangoes in orchard images |
| Ripeness Classification | Classifies detected mangoes by ripeness |
| Harvest Planning | Selects suitable mangoes for harvesting |
| Drone Path Planning | Plans the route between harvest targets |
| Drone Simulation | Simulates drone movement through the orchard |
| Mission Simulation | Combines route planning and mission estimation |
| Dashboard | Displays detection, classification, and simulation results |

## Installation

### Prerequisites

- Python 3.12
- pip
- Git
- Required project datasets

### 1. Clone the Repository

```bash
git clone https://github.com/Dedeepya658/Mango-Drone-Fruit-Detection.git
cd Mango-Drone-Fruit-Detection
```

### 2. Create a Virtual Environment

On Windows:

```bash
python -m venv venv
```

Activate the environment:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Dataset Paths

Download or prepare the required mango detection, mango ripeness, and orchard datasets.

Configure the dataset paths according to the project scripts and configuration files.

## Running the Project

The repository contains application and dashboard modules.

If `app.py` is the main Streamlit application, run:

```bash
streamlit run app.py
```

If `dashboard.py` is the main interface, run:

```bash
streamlit run dashboard.py
```

Use the entry point configured for your final application.

## Project Structure

```text
Mango-Drone-Fruit-Detection/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── app.py
├── dashboard.py
├── inference.py
├── batch_inference.py
├── tiled_inference.py
├── integrate_detection_ripeness.py
│
├── drone_path_planner.py
├── drone_simulation.py
├── harvest_planner.py
├── harvest_planning.py
├── mission_simulation.py
│
├── prepare_detector_v2.py
├── prepare_detector_v4.py
├── prepare_detector_v4_combined.py
├── prepare_ripeness_dataset.py
├── dataset_check.py
├── check_annotations.py
├── check_orchard_v4.py
├── orchard_ripeness_labeler.py
├── test_ripeness_classes.py
│
├── drone_harvest_route.png.jpg
├── project_architecture.png
├── detector_evaluation.png
│
├── datasets/
│   └── Dataset files are not included
│
└── runs/
    └── Training and inference outputs
```

## Future Improvements

- Improve detection performance in complex orchard environments.
- Enhance ripeness classification accuracy.
- Improve drone route optimization.
- Incorporate obstacle-aware path planning.
- Extend the simulation to support additional fruit types.
- Improve dashboard visualization and mission analytics.

## Project Type

Academic Software Engineering and Computer Vision Project

## Author

**Dedeepya Vaddinuri**

Integrated MTech in Software Engineering  
VIT Vellore

GitHub: [Dedeepya658](https://github.com/Dedeepya658)
