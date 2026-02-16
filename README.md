# Parking Lot Detection

A U-Net model for semantic segmentation of parking lots in satellite imagery.

## Problem and Motivation
Automated detection of parking lots from satellite imagery is crucial for urban planning, traffic management, and updating open-source maps. Traditional object detection methods often fail to capture the irregular shapes and boundaries of parking lots, which are essential for accurate area estimation. Semantic segmentation provides a pixel-level classification approach that effectively delineates these complex boundaries, enabling precise mapping and analysis.

## Approach
To address the challenge of precise boundary delineation, I implemented a U-Net architecture, which is well-suited for biomedical image segmentation and adapts effectively to satellite imagery.

*   **Architecture:** Custom U-Net with skip connections to preserve spatial information during upsampling.
*   **Backbone:** Experimented with standard convolutional encoders and transfer learning using ResNet and MobileNetV2 backbones to leverage pre-trained feature extraction.
*   **Loss Function:** `binary_crossentropy` was used to optimize pixel-wise classification.
*   **Optimization:** The model was trained using the Adam optimizer for efficient convergence.
*   **Augmentation:** Applied standard data augmentation techniques (scaling, resizing) to improve model robustness and generalization.

## Dataset
The dataset consists of high-resolution satellite imagery sourced via the Bing Maps API.

*   **Size:** Over 10,000 images covering diverse urban and suburban landscapes.
*   **Annotations:** Ground truth labels were created as binary masks (parking lot vs. background).
*   **Preprocessing:** Images were resized to 128x128 pixels and normalized to a [0, 1] range. Masks were binarized.
*   **Contribution:** This project supported the verification and addition of over 5,000 parking lot features to OpenStreetMap (OSM).

## Results
The primary evaluation metric was Intersection over Union (IoU). The best performing configuration achieved an **84% IoU** on the test set.

| Model Configuration | Encoder | Pretrained | IoU |
| :--- | :--- | :--- | :--- |
| **U-Net (Baseline)** | Custom | No | 78% |
| **U-Net** | MobileNetV2 | Yes | 81% |
| **U-Net (Best)** | **ResNet152** | **Yes** | **84%** |

## Failure Case Analysis
While the model performs well in standard urban environments, several failure modes were identified:

*   **Tree Occlusion:** Dense canopy cover often obscures parking lot boundaries, leading to fragmented segmentation masks.
*   **Shadows:** Strong shadows from nearby tall buildings can be misclassified as non-parking areas.
*   **Rural Inconsistencies:** In rural areas, unpaved or gravel lots are sometimes confused with bare soil or agricultural land due to textural similarities.

## Transfer Learning Experiments
Experiments with transfer learning using ResNet152 and MobileNetV2 encoders pretrained on ImageNet showed significant improvements over the baseline custom encoder. The ResNet152 backbone provided the best feature extraction capabilities, likely due to its deeper architecture capturing more complex spatial hierarchies, resulting in a +6% improvement in IoU over the baseline.

## How to Run

### Requirements
Ensure you have Python installed. Install dependencies:
```bash
pip install -r requirements.txt
```

### Training
To train the model, run the training script:
```bash
python ML_Model.py
```
Or execute the `Training.ipynb` notebook.

### Evaluation
To evaluate the model on the test set:
```bash
python test.py
```

## Repository Structure
```
.
├── ML_Model.py             # U-Net model definition and training loop
├── dataset/                # Directory containing images and masks
│   ├── images/
│   └── masks/
├── Training.ipynb          # Jupyter notebook for training and visualization
├── test.py                 # Evaluation script
├── requirements.txt        # Project dependencies
└── README.md               # Project documentation
```

## Limitations and Future Work
Currently, the model struggles with heavy occlusion and varying lighting conditions. Future work would focus on incorporating multi-spectral data (if available) to distinguish materials better and implementing post-processing techniques like Conditional Random Fields (CRFs) to refine segmentation boundaries. Additionally, expanding the dataset to include more diverse geographic regions would improve generalizability.
