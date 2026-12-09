# AI-Based Autonomous Drone Simulation for Ripened Fruit Detection

## Project Overview

The **AI-Based Autonomous Drone Simulation for Ripened Fruit Detection** is a software-based platform designed to support intelligent fruit harvesting through computer vision, deep learning, and drone simulation.

The system processes orchard images to detect mangoes, classify their ripeness stages, select suitable fruits for harvesting, and plan an optimized drone visiting route.

The project combines mango detection, ripeness classification, harvest planning, drone path planning, and mission simulation into a single workflow. It also provides a Streamlit-based interface for visualizing detection results, statistics, and simulated harvesting routes.

This project focuses on software simulation and decision support. A physical drone is not required.

## Project Objectives

- Detect mangoes in orchard images using deep learning.
- Identify the ripeness stage of detected mangoes.
- Select suitable mangoes for harvesting based on ripeness and confidence criteria.
- Generate a visiting sequence for selected harvest targets.
- Simulate drone movement through the orchard.
- Estimate travel time and total mission duration.
- Visualize detection results, harvest decisions, and drone routes through a dashboard.

## System Architecture

The following architecture illustrates the complete workflow of the project, including datasets, trained models, processing pipeline, mission estimates, data storage, and the Streamlit interface.

![Mango Drone Project Architecture](project_architecture.png)

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| YOLOv8 | Mango object detection |
| CNN / ResNet | Ripeness classification, as represented in the system architecture |
| PyTorch | Deep learning framework |
| OpenCV | Image processing and computer vision |
| Streamlit | Interactive application interface |
| NumPy | Numerical operations |
| Pandas | Data handling and analysis |

## Datasets

The project uses three types of datasets:

### 1. Mango Detection Dataset

Used to train and evaluate the mango object detection model.

The detection model identifies mangoes in orchard images and generates bounding boxes with confidence scores.

### 2. Mango Ripeness Dataset

Used for ripeness classification.

The classification stage identifies the maturity of detected mangoes based on the trained classification model.

### 3. Orchard Dataset

Used for testing the detection and harvesting workflow in orchard environments.

The orchard images provide the input for the integrated detection, harvest selection, and drone simulation pipeline.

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

The system classifies mangoes into ripeness categories represented in the project, including:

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

## Sample Results

### Drone Harvest Route Simulation

The following image demonstrates mango detection, ripeness stages, harvest targets, and the planned drone route.

![Drone Harvest Route Simulation](drone_harvest_route.png.jpg)

### System Architecture

The architecture diagram shows the relationship between the datasets, trained models, processing pipeline, estimates, storage, and output interface.

![System Architecture](project_architecture.png)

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
pip install
