# Bean Leaf Disease Classification

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DimitriGOURIO/Bean_Leaf_Disease_Classification/blob/main/notebooks/Bean_Leaf_Disease_Classification.ipynb)

Detecting two diseases on bean leaves from photos, with only 1,034 training images.

**Final result: 93.75% accuracy on the test set with a fine-tuned EfficientNetV2B0, against 76.56% for a CNN trained from scratch.**

Deep learning group project (3 students), ESILV, 2026.

![Samples from the three classes](figures/dataset_samples.jpg)

## Question

How much does transfer learning help when the training dataset is small?

## Approach

1. **Data:** 1,295 photos in three balanced classes (angular leaf spot, bean rust, healthy), with the original training, validation and test sets.
2. **Baseline:** a CNN with three convolution blocks, trained from scratch.
3. **Data augmentation:** the same CNN with random flips, rotations and zooms.
4. **Transfer learning:** EfficientNetV2B0 pretrained on ImageNet, with a new classification head.
5. **Fine-tuning:** part of the last 20 layers retrained with a learning rate 100 times lower.

The final model was selected on the validation set, then evaluated on the 128 test images.

## Results on the test set

| Model | Accuracy | Macro F1 | Trainable parameters |
|---|---:|---:|---:|
| CNN from scratch | 76.56% | 0.768 | 101,699 |
| CNN + data augmentation | 71.88% | 0.709 | 101,699 |
| EfficientNetV2B0, frozen | 92.97% | 0.930 | 82,179 |
| **EfficientNetV2B0, fine-tuned** | **93.75%** | **0.938** | 892,467 |

- The pretrained model brings most of the improvement.
- Fine-tuning corrects only one more test image than the frozen model, so its gain is not conclusive.
- Data augmentation did not help in this experiment.

![Confusion matrices of the four models](figures/confusion_matrices.png)

## Error analysis

The final model misclassifies 8 images out of 128. Five of these errors confuse the two diseases, and two diseased leaves out of 86 are predicted as healthy.

![Misclassified images](figures/misclassified_images.jpg)

## Limitations

- The test set is small: one image is worth 0.78 points of accuracy.
- Each model was trained once, so the variation between runs was not measured.
- The CNN and EfficientNetV2B0 have different architectures, so pretraining alone does not explain the whole gap.
- The model was not tested on photos taken in other conditions.

## Run the project

**On Google Colab (recommended):** click the badge above, check that a GPU is selected in *Runtime > Change runtime type*, then choose *Runtime > Run all*. The images and the pretrained weights are downloaded automatically.

**On a local computer** (Python 3.10 to 3.13), training is much slower without a GPU:

```bash
pip install -r requirements.txt
jupyter notebook notebooks/Bean_Leaf_Disease_Classification.ipynb
```

Results can change slightly from one run to another because some GPU operations are not deterministic.

## Data

[Beans dataset](https://huggingface.co/datasets/AI-Lab-Makerere/beans), Makerere AI Lab. The images are not stored in this repository.
