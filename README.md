# Smart Campus Road Safety for UMPSA

Detects potholes, cracks and manholes in road photos and gives each photo a risk level.

## Run locally

    pip install -r requirements.txt
    streamlit run app.py

Put the trained weights at `models/best.pt`. Without that file the app runs in test mode with fixed sample boxes.

## Files

- `app.py`: Streamlit interface
- `src/utils.py`: model loading, defect counts and risk level
- `src/preprocess.py`: dataset checks, cleaning and splitting
- `src/augmentation_preview.py`: augmentation examples
- `src/train_baseline.py`: YOLOv8n baseline training
- `notebooks/`: Colab workflow
- `sample_images/`: UMPSA Gambang road photos
- `packages.txt`: system libraries for Streamlit Community Cloud

## Dataset

Road Damage Dataset: Potholes, Cracks and Manholes, https://doi.org/10.5281/zenodo.17834373

## Risk rule

Potholes have weight 3, cracks 1, manholes 0. A larger box raises the weight, up to double at 10% of the image.
High: score of 9 or more, or one pothole covering at least 5% of the image. Moderate: 3 or more. Low: above 0.
These thresholds are project assumptions. Box area depends on camera distance and angle.
