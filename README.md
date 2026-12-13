# DecodeLabs AI Project 2: Data Classification Using AI

A beginner-friendly supervised machine learning project that classifies Iris flowers into three species using the **K-Nearest Neighbors (KNN)** algorithm.

## Project objective

Build a basic classification model using a small dataset. The project follows the workflow described in the DecodeLabs Project 2 training kit:

1. Load and understand a dataset.
2. Scale the input features.
3. Split the data into training and testing sets.
4. Train a KNN classification model.
5. Predict flower classes and evaluate the results.

## Dataset

This project uses the Iris dataset included with scikit-learn, so no separate dataset download is needed.

- 150 samples
- 3 classes: Setosa, Versicolor, and Virginica
- 4 numerical features:
  - Sepal length
  - Sepal width
  - Petal length
  - Petal width

## Technologies

- Python
- pandas
- scikit-learn
- Matplotlib
- Seaborn

## Project structure

```text
DecodeLabs_Project_2_Iris_Classification/
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── outputs/
    ├── classification_report.txt
    ├── confusion_matrix.png
    └── sample_predictions.csv
```

## How to run

### 1. Install Python

Install Python 3.10 or newer if it is not already installed.

### 2. Open the project folder in a terminal

### 3. (Recommended) Create a virtual environment

Windows:

```bash
python -m venv venv
venv\Scripts\activate
```

macOS/Linux:

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the project

```bash
python main.py
```

The program prints dataset information, the train/test sizes, accuracy, F1-scores, a classification report, and a confusion matrix. It also creates the `outputs` folder containing the evaluation files.

## Methodology

### 1. Train-test split

The data is divided into 80% training data and 20% testing data. Stratification keeps the class proportions consistent in both sets.

### 2. Feature scaling

`StandardScaler` standardizes the features. It is fitted only on the training data and then applied to the test data. This avoids using test-set information during training.

### 3. K-Nearest Neighbors

The model uses `KNeighborsClassifier(n_neighbors=5)`. KNN predicts the class of a new sample by considering the classes of its five nearest training samples.

### 4. Evaluation

- **Accuracy:** proportion of test predictions that are correct.
- **Confusion matrix:** shows actual classes against predicted classes.
- **Precision:** how many predictions for a class were correct.
- **Recall:** how many actual samples of a class were identified.
- **F1-score:** harmonic mean of precision and recall.

Macro and weighted F1-scores are reported.

## Expected outcome

The program should successfully classify Iris flowers into Setosa, Versicolor, or Virginica and generate evaluation outputs. Exact scores are produced when the script is run with the specified split and random seed.

## Conclusion

This project demonstrates a complete introductory supervised-learning workflow: data loading, feature scaling, train-test splitting, KNN model training, prediction, and evaluation. It provides practical experience with a standard classification problem.

---
**Internship:** DecodeLabs Industrial Training  
**Project:** Artificial Intelligence - Project 2
