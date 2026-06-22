import os
import numpy as np
import pandas as pd
from transformers import BertTokenizer, BertModel
import torch
from sklearn.semi_supervised import LabelPropagation
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score, confusion_matrix, f1_score
from imblearn.over_sampling import SMOTE
from tqdm import tqdm
import csv
import yaml
import sys

# Function to encode text data using BERT embeddings in batches
def get_bert_embeddings(text_list, model, tokenizer, device, batch_size=16):
    embeddings = []
    for i in tqdm(range(0, len(text_list), batch_size), desc="Generating BERT Embeddings"):
        batch_text = text_list[i:i + batch_size]
        
        # Tokenize the batch of text data
        inputs = tokenizer(batch_text, return_tensors='pt', max_length=512, padding=True, truncation=True)
        
        # Move inputs to the same device as the model
        inputs = {key: value.to(device) for key, value in inputs.items()}
        
        # Get embeddings from BERT (using CLS token representation)
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Take the CLS token (first token) for classification tasks
        batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        embeddings.append(batch_embeddings)
    
    # Concatenate the batch embeddings into a single array
    return np.vstack(embeddings)

# Predict the labels for the unlabeled data in batches
def predict_in_batches(model, embeddings, label, batch_size=16):
    predictions = []
    for i in tqdm(range(0, len(embeddings), batch_size), desc=f"Predicting Label: {label}"):
        batch_embeddings = embeddings[i:i + batch_size]
        batch_pred = model.predict(batch_embeddings)
        predictions.append(batch_pred)
    return np.concatenate(predictions)

# Load the configuration from the YAML file
with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)

if config['classification'] != 'impacts':
    print('PLEASE CHOOSE THE CORRECT CLASSIFICATION SCRIPT FROM CONFIG FILE!')
    sys.exit(0)
    
# Extract values from the YAML configuration
game_name = config['game_name']
game_venue = config['game_venue']
split_ratio = config['split_ratio']
batch_size = config['batch_size']
classification = config['classification']
file_path = config['file_path'].format(classification=classification, game_venue=game_venue, game_name=game_name)
txt_file_name = config['txt_file_name'].format(classification=classification, game_venue=game_venue, game_name=game_name)


dir_path = os.path.dirname(file_path)
if not os.path.exists(dir_path):
    os.makedirs(dir_path)
    print(f"Directory created: {dir_path}")
else:
    print(f"Directory already exists: {dir_path}")

if game_venue == 'Appstore':
    venue_name = 'review' 
else:
    venue_name = 'content' 

# Print loaded values for verification
print(f"Game Name: {game_name}")
print(f"Game Venue: {game_venue}")
print(f"Data Split Ratio: {split_ratio*100}%")
print(f"Batch Size: {batch_size}")
print(f"File Path: {file_path}")
print(f"TXT File Name: {txt_file_name}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load pre-trained BERT model and tokenizer and move the model to the device (GPU or CPU)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased').to(device)

labeled_data = pd.read_csv(config['data_file_impacts'])

# Separate features and labels
X = labeled_data['Reviews']  # Placeholder, replace or drop if SMOTE should not apply to text
y = labeled_data.drop(columns=['Reviews']).astype(int)  # Drop non-label columns

X_embeddings = get_bert_embeddings(X.tolist(), model, tokenizer, device, batch_size)

# Initialize list to accumulate resampled data
X_resampled_list = []
y_resampled = pd.DataFrame()
y_resampled_dict = {}

label_dropcount = 0

# Apply SMOTE to each label independently
for label in y.columns:
    if label in ["Compared Labels", "not_applicable"]:
        print(f"Skipping {label}")
        print('-'*40)
        label_dropcount += 1
        continue
        
    print(f"Original distribution for {label}:\n{y[label].value_counts()}\n")
    
    # Determine `n_neighbors` based on minority class count
    minority_count = y[label].value_counts().min()
    
    if minority_count < 2:
        print(f"Skipping SMOTE for {label} due to insufficient minority samples.")
        print('-'*40)
        label_dropcount += 1
        continue
    else:
        n_neighbors = min(5, minority_count - 1)  # Adjust `n_neighbors` dynamically
        
    # Apply SMOTE with adjusted `n_neighbors`
    smote = SMOTE(random_state=42, k_neighbors=n_neighbors)
    X_resampled_label, y_resampled_label = smote.fit_resample(X_embeddings, y[label])
    
    # Append results for each label
    X_resampled_list.append(X_resampled_label)
    y_resampled_dict[label] = y_resampled_label  # Update the resampled labels for this specific column
    print(f"Resampled distribution for {label}:\n{pd.Series(y_resampled_label).value_counts()}\n")
    print('-'*40)

print(f"Total number of labels: {len(y.columns)}")
print(f"Total number of labels dropped: {label_dropcount}")

# LOAD AND PREPROCESS THE UNLABELED DATA
unlabeled_data =pd.read_csv(config['unlabeled_data_file_impacts'].format(game_venue=game_venue, game_name=game_name))

# Filter out rows where 'label' is 1
filtered_unlabeled_data = unlabeled_data[(unlabeled_data['label'] == 1)]

# Generate embeddings on filtered data
X_unlabeled_embeddings = get_bert_embeddings(filtered_unlabeled_data[venue_name].tolist(), model, tokenizer, device, batch_size)
y_unlabeled = np.full(len(X_unlabeled_embeddings), -1)

split_ratio = 0.2
models = {}
accuracy_list, precision_list, recall_list, f1_list, tpr_list, tnr_list, fpr_list, fnr_list = [], [], [], [], [], [], [], []

for label_idx, (review, label) in enumerate(zip(X_resampled_list, y_resampled_dict.keys())):

    # Split labeled data into training and testing sets
    X_train_embeddings, X_test_embeddings, y_train, y_test = train_test_split(
        review.tolist(), y_resampled_dict[label].tolist(), test_size=split_ratio, random_state=42)

    # Combine labeled training embeddings with "unlabeled" embeddings
    X_combined_embeddings = np.vstack([X_train_embeddings, X_unlabeled_embeddings])
    y_combined = np.concatenate([y_train, y_unlabeled])

    print(f"\nData Insights for {label}!")
    print()
    print(f"labeled data: {len(review.tolist())} \t unlabeled data: {len(X_unlabeled_embeddings)} \t total data: {len(review.tolist())+len(X_unlabeled_embeddings)}")
    print(f"labeled split: {split_ratio} \t train data: {len(X_train_embeddings)} \t test data: {len(X_test_embeddings)}")
    print(f"total data for training: {len(X_unlabeled_embeddings)+len(X_train_embeddings)}")
    print(f"total data for testing: {len(X_test_embeddings)}")
    print(f"\nTraining LabelPropagation model for label {label_idx+1}/{len(y_resampled_dict.keys())}")

    # Initialize and train the model for each label
    label_propagation = LabelPropagation(gamma= 10, kernel= 'knn', max_iter= 1000, n_neighbors= 10, tol= 0.0001)
    label_propagation.fit(X_combined_embeddings, y_combined)
    y_pred_test = label_propagation.predict(X_test_embeddings)
    
    accuracy = accuracy_score(y_test, y_pred_test)
    precision = precision_score(y_test, y_pred_test)
    recall = recall_score(y_test, y_pred_test)
    f1 = f1_score(y_test, y_pred_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred_test).ravel()
    tpr = recall
    fpr = fp / (fp + tn)
    tnr = tn / (tn + fp)
    fnr = fn / (fn + tp)
    
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Test Precision: {precision:.4f}")
    print(f"Test Recall (TPR): {recall:.4f}")
    print(f"Test F1_score: {f1:.4f}")
    print(f"False Positive Rate (FPR): {fpr:.4f}")
    print(f"True Negative Rate (TNR): {tnr:.4f}")
    print(f"False Negative Rate (FNR): {fnr:.4f}")
    print("\nClassification Report after resampling:\n", classification_report(y_test, y_pred_test))

    models[label] = label_propagation   
    accuracy_list.append(accuracy)
    precision_list.append(precision)
    recall_list.append(recall)
    f1_list.append(f1)
    tpr_list.append(tpr)
    fpr_list.append(fpr)
    tnr_list.append(tnr)
    fnr_list.append(fnr)

    print('-'*80)


print(f"Average Test Accuracy: {(sum(accuracy_list) / len(accuracy_list)):.4f}")
print(f"Average Test Precision: {(sum(precision_list) / len(precision_list)):.4f}")
print(f"Average Test Recall: {(sum(recall_list) / len(recall_list)):.4f}")
print(f"Average Test F1-score: {(sum(f1_list) / len(f1_list)):.4f}")
print(f"Average Test TPR: {(sum(tpr_list) / len(tpr_list)):.4f}")
print(f"Average Test FPR: {(sum(fpr_list) / len(fpr_list)):.4f}")
print(f"Average Test TNR: {(sum(tnr_list) / len(tnr_list)):.4f}")
print(f"Average Test FNR: {(sum(fnr_list) / len(fnr_list)):.4f}")

models_pred_list = []

for label, model in models.items():
    prediction = predict_in_batches(model, X_unlabeled_embeddings, label, batch_size=batch_size)
    models_pred_list.append([label if x == 1 else "" for x in prediction])

# Zip the lists, concatenate corresponding elements with commas, and remove spaces
y_pred_unlabeled = [', '.join(filter(lambda x: x.strip(), t)) for t in zip(*models_pred_list)]

# Replace empty strings with 'unidentified'
y_pred_unlabeled = ['unidentified' if item == '' else item for item in y_pred_unlabeled]

impacts_count, unidentified_impacts_count = 0, 0

for i in range(len(y_pred_unlabeled)):
    if y_pred_unlabeled[i] == 'unidentified':
        unidentified_impacts_count += 1
    else:
        impacts_count += 1

# Get indices where label is 1
indices = unlabeled_data.index[(unlabeled_data['label'] == 1)].tolist()

if os.path.exists(file_path):
    # If the file exists, delete it
    os.remove(file_path)
    print(f"'{file_path}' file found and deleted.")

# Check if the length of the indices matches the text_data list
if len(indices) != len(y_pred_unlabeled):
    print("Error: The length of text_data does not match the number of filtered rows.")
else:
    # Create a new column for the text data initialized with None
    unlabeled_data['impacts'] = None  # Initializes the new column with None for all rows

    # Assign text_data to the new column at the specific indices
    for idx, text in zip(indices, y_pred_unlabeled):
        unlabeled_data.loc[idx, 'impacts'] = text

    # Save the updated DataFrame back to a CSV file
    unlabeled_data.to_csv(file_path, index=False, encoding='utf-8-sig', quoting=csv.QUOTE_ALL)

    print(f"The updated DataFrame has been saved to '{file_path}'.")


# Save metrics to a text file
with open(txt_file_name, 'w') as f:
    f.write("Parameters: gamma= 10, kernel= 'knn', max_iter= 1000, n_neighbors= 10, tol= 0.0001\n\n")
    f.write(f"Average Test Accuracy: {(sum(accuracy_list) / len(accuracy_list)):.4f}\n")
    f.write(f"Average Test Precision: {(sum(precision_list) / len(precision_list)):.4f}\n")
    f.write(f"Average Test Recall: {(sum(recall_list) / len(recall_list)):.4f}\n")
    f.write(f"Average Test F1-score: {(sum(f1_list) / len(f1_list)):.4f}\n")
    f.write(f"Average Test TPR: {(sum(tpr_list) / len(tpr_list)):.4f}\n")
    f.write(f"Average Test FPR: {(sum(fpr_list) / len(fpr_list)):.4f}\n")
    f.write(f"Average Test TNR: {(sum(tnr_list) / len(tnr_list)):.4f}\n")
    f.write(f"Average Test FNR: {(sum(fnr_list) / len(fnr_list)):.4f}\n\n")
    f.write(f"Total number of reviews with unlabeled impacts: {len(y_pred_unlabeled)}\n")
    f.write(f"Total number of reviews with identified impacts: {impacts_count}\n")
    f.write(f"Total number of reviews with unidentified impacts: {unidentified_impacts_count}\n")