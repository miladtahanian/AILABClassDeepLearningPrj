# AILABClassDeepLearningPrj

# Image Classification Using ResNet18

## Project Description

This project uses a pretrained ResNet18 model from PyTorch to classify images. The user enters the path of an image, and the program predicts what object is shown in the image.

The model is already trained on the ImageNet dataset, so no additional training is required.

---

## Objectives

* Learn how to use pretrained deep learning models.
* Understand image preprocessing in PyTorch.
* Perform image classification on custom images.
* Display prediction results with confidence scores.

---

## Tools and Libraries

* Python
* PyTorch
* TorchVision
* Pillow (PIL)

---

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

---

## How to Run

Run the Python file:

```bash
python Code.py
```

Enter the image path when prompted:

```text
Enter image path:
> BMW.jpeg
```

---

## Example Output

```text
============================================================
TOP 5 PREDICTIONS
============================================================
1. sports car                     44.97%
2. racer                          25.12%
3. car wheel                      11.71%
4. beach wagon                    6.21%
5. grille                         2.89%

Most Likely Prediction:
sports car (44.97%)
```

---

## Project Workflow

1. Load the pretrained ResNet18 model.
2. Read the image provided by the user.
3. Preprocess the image.
4. Run the image through the model.
5. Display the top predictions.

---

## Conclusion

This project demonstrates a simple image classification system using a pretrained deep learning model. It shows how artificial intelligence can identify objects in images with minimal code and without training a model from scratch.
