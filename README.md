# facial-recognition-task
 My teammate Mostafa Ahmed and I built a Siamese Neural Network for face verification and recognition, it was built with TensorFlow/Keras using transfer learning (MobileNetV2). Trained with contrastive loss to learn facial similarity from very small datasets, and capable of identifying known faces or flagging unknown ones

## How It Works

Two images are passed through a shared, pretrained MobileNetV2 network to get their embeddings. The distance between the embeddings tells us how similar the faces are — small distance means same person, large distance means different people.

## Dataset Structure
dataset/
├── person1/
│   ├── image1.jpg
│   └── image2.jpg
├── person2/
│   ├── image1.jpg
│   └── image2.jpg  

Folder name = person's label. Any number of people/images is supported.

## Usage

1. Open the notebook in Google Colab (enable GPU: `Runtime → Change runtime type → T4 GPU`)
2. Run all cells top to bottom
3. Upload your dataset as a `.zip` when prompted
4. Use `recognize_image()` to identify a person, or `compare_two_images()` to check if two photos match

## Requirements
tensorflow, opencv-python-headless, numpy, matplotlib, scikit-learn

## Troubleshooting

| Issue | Fix |
|-------|-----|
| Confuses different people | Decrease `threshold` (e.g. 0.6 → 0.45) |
| Low accuracy | Add more photos per person (5-10+, varied angles/lighting) |


