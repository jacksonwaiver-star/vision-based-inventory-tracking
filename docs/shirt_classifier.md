# Shirt classification after segmentation

The classifier uses ResNet-18 with pretrained ImageNet weights through PyTorch and TorchVision. ResNet-18 extracts visual features with convolutional and residual layers. Its final classifier is replaced with a layer that has one output per shirt label. Start with a frozen pretrained backbone and train the new classification head on your own segmented shirt photos. The model is trained on shirt identities, so each label can distinguish similar colors and patterns.

The segmentation stage remains responsible for separating shirts from the rest of each photo. Before classification, transparent pixels are composited onto neutral gray. The shirt is resized to fit a 224 by 224 image without changing its proportions, then normalized using ImageNet statistics. This prevents invisible background pixels in transparent PNGs from influencing the classifier.

## Training data

Run the segmentation model first. Inspect each overlay and only label good shirt crops. Copy each generated shirt.png into the appropriate class folder using the original camera photo name to avoid collisions.

```text
local_images/
  classifier_data/
    train/
      blue_white_stripes/
        clean_0001.png
        clean_0002.png
      pink/
        clean_0101.png
      ...other shirt labels...
    val/
      blue_white_stripes/
        clean_0301.png
      pink/
        clean_0401.png
      ...same shirt labels...
```

Use one folder for each of your seven shirts in both splits. The classifier learns the class count and names from these folders. Capture a variety of lighting, distances and orientations. Split by capture session so nearly identical photos do not appear in both training and validation. Keep separate holdout photos for a later final evaluation.

## Train on the development PC

Install the dependencies on your Windows computer. For GPU support, install a CUDA-enabled compatible PyTorch and TorchVision build using the [PyTorch installation selector](https://pytorch.org/get-started/locally/).

```powershell
python -m pip install -r ml/requirements.txt
python ml/shirt_classifier.py train
```

The model automatically uses CUDA when available. The first training run downloads ImageNet weights. Training prints loss and accuracy for both train and validation sets, saves the best validation checkpoint to local_images/models/shirt_classifier.pt, and writes a JSON training history beside it. No model weights or personal photos are committed.

## Classify segmented photos

```powershell
python ml/object_segmentation.py
python ml/shirt_classifier.py predict
```

Batch prediction finds only shirt.png files from the segmentation outputs. Results are saved in local_images/classification_results.json with each source, predicted class and softmax probabilities. A missing segmentation crop is skipped. A softmax score is not a calibrated probability of correctness. Inspect the predictions before using them to alter inventory counts. Predictions are limited to the learned shirt classes, and this baseline does not detect unknown shirts.

## Tests

```powershell
python -m unittest discover -s tests -p "test_shirt_classifier.py" -v
```

The offline tests cover transparency, padding, crop selection, training labels and checkpoint class order. A separate test verifies the ResNet-18 output shape and frozen backbone if PyTorch and TorchVision are installed. Actual training and accuracy evaluation require your labeled photos.

References: [TorchVision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) and [PyTorch transfer learning](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html).

## Reusable modules and experimentation

The original training and prediction commands and checkpoint format still work. Implementation is split into:

- `ml/classifier/config.py`: shared paths and model constants.
- `ml/classifier/data.py`: transparent image preprocessing and data loaders.
- `ml/classifier/model.py`: ResNet-18, trainable layers, optimizer and checkpoint metadata.
- `ml/classifier/training.py`: training/validation and checkpoint saving, with an optional epoch callback.
- `ml/classifier/inference.py`: checkpoint loading and predictions.
- `ml/classifier/tracking.py`: optional MLflow experiment orchestration.
- `ml/shirt_classifier.py`: CLI and compatibility imports.

Configure a fresh run with `--learning-rate`, `--backbone-learning-rate` and `--trainable-stage head|layer4`. The default is still the frozen-backbone baseline. To fine-tune the last residual stage after a baseline run, use a new checkpoint path:

```powershell
python ml/shirt_classifier.py train --trainable-stage layer4 --initial-checkpoint local_images/models/shirt_classifier.pt --checkpoint local_images/models/shirt_classifier_finetuned.pt
```

Fine-tuning uses separate learning rates for the head (0.001) and unfrozen backbone (0.0001), retains batch normalization running statistics, and starts a new optimizer. Class names and order must match the original checkpoint.

### Jupyter and local MLflow

Run from the project root:

```powershell
python -m pip install -r ml/requirements-experiments.txt
mlflow server --backend-store-uri sqlite:///local_images/mlflow.db --artifacts-destination ./local_images/mlflow_artifacts --host 127.0.0.1 --port 5000
```

Leave the tracking server running. In VS Code, open `notebooks/experimentation.ipynb` with the same Python environment. Run the setup and configuration cells, then the baseline experiment. You can change settings and train fresh experiments, or run the optional fine-tuning cell with a baseline checkpoint. Watch the metrics in [MLflow](http://127.0.0.1:5000). Each run logs hyperparameters, epoch metrics, best validation metrics, the best model checkpoint and its JSON history. No private images or model artifacts are committed; these outputs are stored in the Git-ignored `local_images/` directory. MLflow is an optional dependency and is not required for the original CLI.

Compare results using the same split and seed, and retain a separate final held-out test set. Do not treat validation results as an unbiased final estimate after selecting a model.

Run the classifier and tracking tests with:

```powershell
python -m unittest discover -s tests -p "test_shirt_classifier*.py" -v
```
