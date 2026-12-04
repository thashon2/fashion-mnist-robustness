# Clothing Image Classification Using CNNs

**ARTE 4110U – Deep Learning Architecture & Algorithms**  
**Group 24 – G24Systems**

## Project Overview

This project explores the use of Convolutional Neural Networks (CNNs) to recognize and classify multiple clothing attributes from colour images. The system is designed to identify three separate characteristics of a clothing item: **clothing category, dominant colour, and pattern**.

Rather than limiting classification to a single output, our project investigates whether deep learning models can recognize multiple attributes from the same image. For example, given an image of a clothing item, the system could identify it as a "blue striped shirt" or a "black plain T-shirt."

To investigate this, we implemented and compared two different CNN approaches:

- **Independent CNNs:** Three separately trained CNN models, each responsible for predicting one clothing attribute.
- **Multi-task CNN:** A single CNN architecture that shares its feature extraction layers and uses three separate output heads to predict category, colour, and pattern simultaneously.

The main objective is to determine whether sharing learned image features across multiple classification tasks can provide comparable classification performance while significantly reducing the overall number of model parameters.

This project also examines the trade-off between model complexity, computational efficiency, and classification accuracy. By comparing both approaches under the same dataset and training conditions, we aim to better understand the advantages and limitations of multi-task learning for clothing image classification.

## Research Objectives

The main objectives of this project are:

- Prepare and preprocess a clothing image dataset suitable for multiple classification tasks.
- Develop independent CNN models to establish a baseline for category, colour, and pattern classification.
- Implement a shared multi-task CNN architecture with three separate classification heads.
- Compare the classification performance of both approaches using accuracy and macro-F1 scores.
- Investigate the impact of shared feature extraction on model complexity and parameter efficiency.
- Analyze classification errors, class imbalance, and potential limitations of multi-task learning.
- Develop an inference interface to demonstrate the clothing classification system.

## Dataset

We used the [Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small) dataset from Kaggle, which contains approximately 44,000 colour product images and their associated metadata.

The original dataset includes clothing images alongside information such as product type, colour, and product descriptions. We used this metadata to prepare the classification labels required for our three prediction tasks.

The dataset provides category and colour labels through the `articleType` and `baseColour` fields. Since pattern labels aren't provided directly, we identified possible patterns using keywords found in product names and descriptions.

For Milestone 2, we worked with 858 filtered clothing images after removing records with missing information, invalid image files, and duplicate images.

### Dataset Classes

The experiment uses the following classification categories:

| Attribute | Classes | Number of Classes |
|---|---|---:|
| Category | Kurtas, Shirts, Sweaters, Tops, Tshirts | 5 |
| Colour | Black, Blue, Green, Red, White | 5 |
| Pattern | Plain, Striped, Checked, Floral | 4 |

### Dataset Split

The filtered dataset was divided into training, validation, and testing subsets using a fixed random seed of 42.

| Split | Images | Percentage |
|---|---:|---:|
| Training | 600 | 69.9% |
| Validation | 129 | 15.0% |
| Testing | 129 | 15.0% |
| **Total** | **858** | **100%** |

The training set is used to update model parameters through backpropagation. The validation set is used to monitor model performance during training and select the best-performing checkpoints. The testing set is reserved for evaluating the models on images that weren't used during training or checkpoint selection.

### Data Cleaning and Preprocessing

Before training, several preprocessing steps were applied to ensure that the images and labels were suitable for CNN training.

These steps included:

1. Removing records with missing category or colour information.
2. Excluding invalid or unreadable image files.
3. Removing duplicate images from the dataset.
4. Preparing category and colour labels using the available dataset metadata.
5. Generating possible pattern labels using keywords from product names.
6. Converting images into RGB format.
7. Resizing all images to a consistent resolution of 128 × 128 pixels.
8. Normalizing image values before passing them into the models.

Pattern labels haven't been fully verified manually, so some images may contain incomplete or incorrectly assigned labels. This is an important limitation when interpreting the pattern classification results.

### Data Augmentation

To improve the models' ability to recognize clothing images under slightly different image conditions, we applied random affine transformations to the training images.

The augmentation techniques included:

- Random rotations of up to 10 degrees.
- Random translations of up to 10%.

These transformations introduce small variations in image positioning and orientation, helping the models learn more general visual features rather than memorizing the exact appearance of individual training images.

Validation and testing images aren't augmented, ensuring that model evaluation is performed using the original image inputs.

## Models and Training

We implemented two different CNN approaches using Python and PyTorch. Both approaches use the same general convolutional architecture so that their classification performance and parameter requirements can be compared.

### 1. Independent CNN Models (Baseline)

The baseline implementation consists of three independently trained CNN models.

Each model is responsible for predicting one specific clothing attribute:

- **Category CNN:** Identifies the type of clothing, such as shirts, sweaters, or T-shirts.
- **Colour CNN:** Predicts the dominant clothing colour.
- **Pattern CNN:** Identifies the clothing pattern, such as plain, striped, checked, or floral.

Although all three models use the same general network architecture, each has its own feature extraction layers and learned parameters.

This approach allows each CNN to specialize in its assigned classification task without being influenced by the training objectives of the other tasks.

The three independent models serve as the baseline against which the proposed multi-task architecture is evaluated.

### 2. Multi-task CNN

The proposed multi-task CNN uses one shared feature extraction network connected to three separate classification heads.

Instead of training three independent feature extractors, the shared architecture processes each input image once and learns visual features that can be used across all three classification tasks.

The architecture consists of:

- **Shared CNN Backbone:** Extracts general visual features from the input clothing image.
- **Category Output Head:** Predicts one of five clothing categories.
- **Colour Output Head:** Predicts one of five dominant colours.
- **Pattern Output Head:** Predicts one of four clothing patterns.

Each output head receives the features generated by the shared backbone and independently produces its classification prediction.

The model uses a combined loss function consisting of the individual classification losses from all three tasks. This allows the shared feature extractor and classification heads to be trained together.

One of the main advantages of this architecture is that it avoids duplicating the feature extraction layers across three separate networks. This significantly reduces the overall parameter count and makes the model more compact.

However, sharing features can also introduce challenges. Since all three tasks contribute to updating the same backbone, improvements in one classification task may negatively affect another. This is commonly associated with negative transfer in multi-task learning.

### CNN Architecture

Both approaches use three convolutional layers with 32, 64, and 128 output channels.

Each convolutional layer uses a 3 × 3 kernel followed by ReLU activation and max pooling.

The general architecture follows this sequence:

1. Input image of size 128 × 128 RGB.
2. First convolutional layer with 32 output channels.
3. ReLU activation and max pooling.
4. Second convolutional layer with 64 output channels.
5. ReLU activation and max pooling.
6. Third convolutional layer with 128 output channels.
7. ReLU activation and max pooling.
8. Adaptive average pooling to generate a feature representation.
9. Fully connected classification layer or layers.

For the independent models, the final classification layer produces predictions for one task.

For the multi-task model, the shared feature representation is passed into three parallel classification heads containing five, five, and four output units respectively.

### Training Settings

The following settings were used during the preliminary experiments:

| Setting | Value |
|---|---|
| Framework | PyTorch |
| Programming Language | Python |
| Image Size | 128 × 128 RGB |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Epochs | 10 |
| Loss Function | Cross-entropy |
| Activation Function | ReLU |
| Environment | Google Colab |
| Random Seed | 42 |

### Loss Function and Optimization

Cross-entropy loss was used for the classification tasks.

For the independent CNNs, each network minimizes the loss associated with its individual prediction task.

For the multi-task CNN, the three classification losses are combined into an overall loss. This allows the network to optimize category, colour, and pattern predictions simultaneously.

The Adam optimizer was used to update the model parameters during training, with an initial learning rate of 0.001 and a batch size of 32.

All four model configurations were trained for 10 epochs using the same training and validation partitions to provide a consistent preliminary comparison.

## Implementation and Development Environment

The project was developed using Python and PyTorch, with Google Colab providing the primary environment for model training and experimentation.

The implementation includes:

- Dataset downloading and preparation.
- Image filtering and preprocessing.
- Classification label preparation.
- Training and validation data splitting.
- CNN model initialization.
- Model training and optimization.
- Validation and checkpoint selection.
- Performance evaluation.
- Confusion matrix generation.
- Learning curve visualization.
- Sample image predictions.
- Model checkpoint saving and exporting.

The GitHub repository contains the main experiment notebook, supplementary implementation files, dependency information, and supporting project documentation.

## How to Run

The main experiment is in `final_milestone2 (1).ipynb`.

### 1. Open the Notebook

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `final_milestone2 (1).ipynb` from this repository.
3. Select **Runtime → Change runtime type → T4 GPU**, if available.
4. Run the notebook cells from top to bottom.

### 2. Install Dependencies

The notebook includes a setup cell for installing the required packages.

```python
!pip -q install kagglehub pandas numpy pillow scikit-learn matplotlib torch torchvision
```

The project uses these libraries for the following purposes:

| Library | Purpose |
|---|---|
| PyTorch | CNN model development and training |
| Torchvision | Image transformations and preprocessing |
| KaggleHub | Downloading the Fashion Product Images dataset |
| Pandas | Dataset and metadata manipulation |
| NumPy | Numerical operations |
| Pillow | Image loading and processing |
| Scikit-learn | Classification evaluation metrics |
| Matplotlib | Learning curves and result visualization |

### 3. Download the Dataset

The notebook downloads the dataset using KaggleHub.

```python
import kagglehub

dataset_path = kagglehub.dataset_download(
    "paramaggarwal/fashion-product-images-small"
)
```

After downloading, the images and associated metadata are processed to select the required clothing categories, colours, and patterns.

The selected images are then resized, normalized, and divided into training, validation, and testing sets.

### 4. Train the Models

The notebook trains the independent CNNs and the shared multi-task CNN.

The main training call is:

```python
run('prepared', 'runs', epochs=10, batch_size=32, model='all')
```

The `model='all'` setting runs the experiment for all model configurations.

During training, the models process batches of images, calculate classification losses, and update their parameters using backpropagation and the Adam optimizer.

Validation is performed throughout training to monitor generalization performance. The best checkpoint for each model is selected based on the lowest validation loss.

### 5. View the Results

After training, the notebook displays the model evaluation results and supporting visualizations.

These include:

- Classification accuracy.
- Macro-F1 scores.
- Training and validation learning curves.
- Confusion matrices.
- Sample image predictions.
- Model parameter comparisons.

Experiment files are saved in the `runs/` folder.

The notebook also includes an export step for downloading the experiment results as `milestone2_results.zip`.

## Evaluation Metrics

We evaluate the models using classification accuracy and macro-F1 scores.

**Accuracy:** Measures the proportion of correctly classified images out of the total number of evaluated images.

**Macro-F1:** Calculates the F1 score independently for each class and then takes the average across all classes. Unlike accuracy, macro-F1 gives equal importance to each class, making it useful when the dataset contains unequal numbers of examples.

We also examine model parameter counts, learning curves, and confusion matrices to better understand the differences between the independent and multi-task architectures.

Confusion matrices are particularly useful for identifying which classes are frequently confused with one another. For example, the pattern classifier may incorrectly identify checked or striped clothing as plain.

## Milestone 2 Results

All four model configurations were trained for 10 epochs. The following preliminary results were recorded on the validation set.

### Classification Performance

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Independent CNN – Category | 53.49% | 0.2532 |
| Independent CNN – Colour | 67.44% | 0.5788 |
| Independent CNN – Pattern | 55.81% | 0.3253 |
| Multi-task CNN – Category | 46.51% | 0.2175 |
| Multi-task CNN – Colour | 68.22% | 0.6344 |
| Multi-task CNN – Pattern | 41.09% | 0.2298 |

### Results Analysis

The preliminary results demonstrate differences in classification performance between the two approaches.

The independent CNN models performed better in clothing category and pattern classification. The category model achieved 53.49% accuracy compared with 46.51% for the multi-task model. Similarly, the independent pattern model achieved 55.81% accuracy compared with 41.09% for the multi-task model.

However, the multi-task CNN performed slightly better in colour classification, achieving 68.22% accuracy compared with 67.44% for the independent colour model.

The macro-F1 results show a similar pattern. The multi-task model achieved a higher macro-F1 score for colour classification, while the independent models performed better for category and pattern classification.

These findings suggest that sharing feature extraction layers does not necessarily improve performance across every classification task. While the shared model can learn features that are useful across multiple attributes, certain tasks may benefit from having their own dedicated feature extraction networks.

### Model Parameter Comparison

One of the main advantages of the multi-task architecture is its reduced model complexity.

| Architecture | Total Parameters |
|---|---:|
| Three Independent CNNs | 281,550 |
| Multi-task CNN | 95,054 |
| **Parameter Reduction** | **Approximately 66.2%** |

The multi-task CNN uses approximately 95,054 parameters, compared with 281,550 parameters across the three independent CNNs combined.

This represents an approximate 66.2% reduction in the total number of model parameters.

The reduction is achieved by sharing the convolutional feature extraction layers instead of maintaining three separate feature extractors.

This makes the multi-task architecture more parameter-efficient and potentially more suitable for applications where model size and computational requirements are important considerations.

However, the reduction in parameters comes with a trade-off in classification performance, particularly for category and pattern recognition.

Overall, the preliminary results highlight a balance between classification accuracy and model efficiency.

**Note:** These results are preliminary validation results from Milestone 2. They should not be interpreted as final held-out test results. Further testing and experimentation are required to determine the final performance of both architectures.

## Inference and Web-Based Demonstration

The project also includes work toward an inference pipeline and a Streamlit-based web interface.

The purpose of the interface is to allow users to interact with the trained clothing classification models without having to run the complete training process again.

The intended workflow is:

1. A user uploads a clothing image through the interface.
2. The selected trained model loads the image.
3. The image is resized and normalized using the same preprocessing steps used during training.
4. The CNN processes the image and generates classification predictions.
5. The system displays the predicted clothing category, colour, and pattern along with their corresponding confidence scores.

The multi-task model can generate all three predictions using a single forward pass through its shared feature extractor and output heads.

The independent approach requires predictions from three separately trained models.

Saved model checkpoints can be loaded for inference without retraining the networks.

The Streamlit interface is intended to provide a simple demonstration of the system's classification capabilities. Its live prediction functionality should only be considered complete once the trained checkpoints have been successfully loaded and tested through the interface.

## Repository Structure

```text
fashion-mnist-robustness/
├── final_milestone2 (1).ipynb
├── README.md
├── CONTRIBUTIONS.md
├── requirements.txt
├── .gitignore
├── src/
├── tests/
└── reports/
```

| File / Folder | Description |
|---|---|
| `final_milestone2 (1).ipynb` | Main experiment, training, evaluation, and saved outputs |
| `README.md` | Project overview, setup instructions, methodology, and results |
| `CONTRIBUTIONS.md` | Individual team contributions |
| `src/` | Supplementary CNN training code |
| `tests/` | Basic tests for the supplementary implementation |
| `requirements.txt` | Required Python packages |
| `reports/` | Milestone reports and supporting files |
| `.gitignore` | Excludes datasets, temporary files, and virtual environments |

The completed notebook is the main implementation used for our reported results. The separate scripts in `src/` are supplementary and weren't used to generate those results.

## Challenges and Limitations

Several challenges were encountered during the development and experimentation process.

### 1. Pattern Label Reliability

One of the main challenges has been obtaining reliable pattern labels.

Unlike category and colour, pattern information wasn't directly available as a structured label in the original dataset. Instead, patterns were inferred using keywords from product names and descriptions.

This approach can introduce incorrect or incomplete labels because product descriptions don't always accurately represent the visual appearance of the clothing item.

For example, a product name may not mention a pattern even when the image clearly contains one.

### 2. Dataset Size

Although the original Kaggle dataset contains approximately 44,000 images, our preliminary experiment used only 858 filtered clothing images.

This relatively small dataset limits the variety of examples available for training and makes it more difficult for the CNNs to learn general visual patterns.

A larger dataset could help improve classification performance and reduce overfitting.

### 3. Class Imbalance

The number of images available for each classification class isn't necessarily equal.

Some pattern categories, particularly floral, have fewer examples than other classes. This can cause the models to become biased toward more frequently represented classes.

The macro-F1 metric helps identify this issue by giving equal importance to each class during evaluation.

### 4. Multi-task Learning and Negative Transfer

The multi-task architecture shares its feature extraction layers across all three classification tasks.

Although this reduces duplicated parameters, it also means that all three tasks influence the same shared network.

Learning features that benefit one task may not necessarily improve another task. This can result in negative transfer, where sharing information between tasks reduces performance on an individual classification objective.

The preliminary results suggest that category and pattern classification may benefit from more specialized feature extraction.

### 5. Experimental Limitations

The preliminary comparison was based on a single random seed and training configuration.

This makes it difficult to determine whether the observed performance differences would remain consistent across multiple training runs.

Additional experiments using different random seeds, learning rates, and augmentation methods would help provide a more reliable comparison.

## Challenges and Next Steps

For the next stage of development, we plan to focus on improving classification reliability, expanding the evaluation process, and completing the inference demonstration.

Our planned improvements include:

- Review and manually verify more pattern labels.
- Expand the dataset to include additional clothing images.
- Investigate class imbalance and its effect on classification performance.
- Experiment with different learning rates and data augmentation techniques.
- Investigate class-weighted loss functions to improve underrepresented classes.
- Test different multi-task loss weighting methods.
- Analyze confusion matrices to identify common classification errors.
- Run additional experiments using multiple random seeds.
- Evaluate the final models on the held-out test set.
- Compare the final accuracy, macro-F1, and model parameter counts.
- Complete and test the Streamlit-based inference interface.

These improvements will help determine whether the multi-task architecture can achieve more consistent classification performance while maintaining its advantage in parameter efficiency.

## Conclusion

This project demonstrates how convolutional neural networks can be used to classify multiple clothing attributes from colour images.

By implementing both independent CNNs and a shared multi-task CNN, we investigated the trade-off between classification performance and model complexity.

The preliminary results showed that the independent models achieved better accuracy for category and pattern classification, while the multi-task model performed slightly better for colour classification.

However, the most significant advantage of the multi-task architecture was its reduction in model parameters. With approximately 95,054 parameters compared with 281,550 across the independent models, the shared architecture achieved an approximate 66.2% reduction in parameter count.

These findings demonstrate that multi-task learning can provide a more compact model, although sharing features does not guarantee improved classification accuracy across every task.

Further improvements to the dataset, pattern labels, training methodology, and evaluation process are necessary to determine whether the multi-task architecture can achieve more consistent performance.

## Team Members

**Group 24 – G24Systems**

- Abdul Aziz Syed
- Thashon Srikantharajah
- Umair Ahmed

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the group's individual contributions and responsibilities.

## References

[1] P. Aggarwal, "Fashion Product Images (Small)," Kaggle, 2019. [Dataset](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small).

[2] R. Caruana, "Multitask Learning," *Machine Learning*, vol. 28, pp. 41–75, 1997.

[3] Z. Liu et al., "DeepFashion: Powering Robust Clothes Recognition and Retrieval with Rich Annotations," Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016.
