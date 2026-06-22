# Introduction

This project aims to perform classification video game reviews from Playstore and Appstore using BERT-based and Label Propagation models. The provided scripts allows for binary, multiclass, and impact-based classification of mobile app reviews. The pipeline involves loading data, pre-processing, training a model, and evaluating results.

The configuration settings are stored in the `config.yaml` file, which allows easy customization of parameters like dataset paths, classification type, and model hyperparameters.

# Setting Up the Environment
To ensure a smooth setup, follow the steps below to create a conda environment for this project.

## Step 1: Install Conda
Ensure that you have Conda installed on your system. You can download it from [Anaconda](https://www.anaconda.com/) or install [Miniconda](https://docs.anaconda.com/miniconda/).

## Step 2: Create a New Conda Environment
Run the following command to create a new environment with Python 3.10.15:

```
conda create --name bert_classification_env python=3.10.15
```

## Step 3: Activate the Environment
Activate the newly created environment using:

```
conda activate bert_classification_env
```

## Step 4: Install Dependencies
Install the required packages by running the following command:

```
pip install -r requirements.txt
```

### Note on PyTorch and CUDA Compatibility
The provided requirements.txt specifies:

```
torch==2.5.0+cu121
```

Ensure that your GPU supports CUDA 12.1. If you have a different CUDA version installed, replace the torch installation command with an appropriate version by checking compatibility at the [PyTorch](https://pytorch.org/get-started/locally/) website.

Example for CUDA 11.8:

```
pip install torch==2.5.0+cu118 torchvision
```

## Step 5: Dataset Format
There are two types of dataset involved in this project,

1. Labelled Data
2. Unlabelled Data

To run the binary, multi-label, and multi-impacts classfication, the datasets must be in a specific format explained below.

**Note:** All input data files must be in CSV format. Excel sheets are not accepted by the code.

### 1. Labelled Data
**For binary classification**

The CSV file must contain the following columns:
```
Reviews	    Compared Labels
```
"Reviews" contains the text reviews data and "Compared Labels" are output labels, i.e., 0 and 1.

For Example, 
```
Reviews	                               Compared Labels
1. Lorem ipsum dolor sit amet                  0
2. consectetur adipiscing elit                 1
...
```

where, "0" refers to non-dark pattern and "1" refers to dark pattern.

**For multi-label classification**

The CSV file must contain the following columns:
```
Reviews	    Labels
```
"Reviews" contains the text reviews data and "Labels" are output multi-labels.

For Example, 
```
Reviews	                               Labels
1. Lorem ipsum dolor sit amet          x, y, z
2. consectetur adipiscing elit         Non-dark pattern
...
```
For reviews that has no multi-label, put it as "Non-dark pattern".

**For multi-impacts classification**

The CSV file must contain the following columns:
```
Reviews	    Impacts
```
"Reviews" contains the text reviews data and "Impacts" are output multi-impacts labels.

For Example, 
```
Reviews	                               Labels
1. Lorem ipsum dolor sit amet          x, y, z
2. consectetur adipiscing elit         
...
```
For reviews that has no multi-impacts, put it as blank cell.

### 2. For Unlabelled Data

The reviews data from Playstore and Appstore must be formatted in the following columns format,

For Playstore:
```
reviewId	userName	userImage	content	score	thumbsUpCount	reviewCreatedVersion	at
```

For Appstore:
```
date	developerResponse	review	rating	isEdited	userName	title
```

Due to privacy reasons, we cannot share the reviews and user information.

## Step 6: Data Pre-processing
Data pre-processing is a necessary step before running the code. After ensuring the correct dataset format in the previous step, you must preprocess your labelled data.

Data preprocessing is only required for multi-label and multi-impacts classification. There are separate functions for each task in `dataprep.py` script.

- For multi-label classification data preprocessing, run this function in the script -> `preprocess_multilabel_cls_data`. Please ensure correct input and output data paths.
- For multi-impacts classification data preprocessing, run this function in the script -> `preprocess_impacts_multi_cls_data`. Please ensure correct input and output data paths.

# Running the Code
Congratulations, the environment set up is complete. Follow these steps to run the code:

## 1. Check and Edit the Configuration:
- Open `config.yaml` to set the classification type (binary, multiclass, or impacts).
- Ensure correct paths for labeled and unlabeled data. Note that binary classification requires raw reviews, multiclass and impacts classification requires the reviews to be binary classified first.
- Adjust hyperparameters if needed. Note that hyperparameters are tuned only for binary classification task.

## 2. Run the Python Script:
```
python binary.py    # for binary classification
```

## 3. Output Files:
- Processed results will be saved according to the paths specified in `config.yaml`, such as:

```
data/{classification}/{game_venue}/{game_name}.csv
data/{classification}/{game_venue}/{game_name}.txt
```

# Troubleshooting
If you encounter issues during installation or running the script, consider the following:

- Ensure all dependencies are correctly installed.
- Verify CUDA compatibility if using a GPU.
- Check the paths specified in `config.yaml` to ensure correct data file locations.
- Check the paths for data preprocessing.

# Additional Notes
- The script reads paths dynamically from the `config.yaml` file.
- For multiclass and impact classification, different datasets are used.
- Batch sizes and split ratios can be adjusted within the config file. 

For further queries, reach out to the project maintainers.

