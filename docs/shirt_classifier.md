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
