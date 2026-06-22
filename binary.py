import numpy as np
import pandas as pd
from transformers import BertModel, BertTokenizer
import torch
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, f1_score
from sklearn.semi_supervised import LabelPropagation
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm  # Progress bar for tracking batches
import os
import yaml
import sys

# Function to encode text data using BERT embeddings in batches
def get_bert_embeddings_in_batches(text_list, model, tokenizer, device, batch_size=16):
    embeddings = []
    
    # Process the text data in batches
    for i in tqdm(range(0, len(text_list), batch_size), desc="Generating BERT Embeddings"):
        batch_text = text_list[i:i + batch_size]
        
        # Tokenize the batch of text data
        inputs = tokenizer(batch_text, return_tensors='pt', max_length=512, padding=True, truncation=True)
        
        # Move inputs to the same device as the model
        inputs = {key: value.to(device) for key, value in inputs.items()}
        
        # Get embeddings from BERT (using CLS token representation)
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Take the CLS token (first token) for classification tasks and move to CPU
        batch_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        
        # Append batch embeddings
        embeddings.append(batch_embeddings)
    
    # Concatenate the batch embeddings into a single array
    return np.vstack(embeddings)

# Predict the labels for the unlabeled data in batches
def predict_in_batches(model, embeddings, batch_size=16):
    predictions = []
    for i in tqdm(range(0, len(embeddings), batch_size), desc="Predicting Labels"):
        batch_embeddings = embeddings[i:i + batch_size]
        batch_pred = model.predict(batch_embeddings)
        predictions.append(batch_pred)
    return np.concatenate(predictions)

# Load the configuration from the YAML file
with open('config.yaml', 'r') as file:
    config = yaml.safe_load(file)

if config['classification'] != 'binary':
    print('PLEASE CHOOSE THE CORRECT CLASSIFICATION SCRIPT FROM CONFIG FILE!')
    sys.exit(0)

# Extract values from the YAML configuration
game_name = config['game_name']
game_venue = config['game_venue']
split_ratio = config['split_ratio']
batch_size = config['batch_size']
param_grid = config['param_grid']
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
print(f"Parameter Grid: {param_grid}")
print(f"File Path: {file_path}")
print(f"TXT File Name: {txt_file_name}")

# Check for GPU availability and use it if available
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load pre-trained BERT model and tokenizer and move the model to the device (GPU or CPU)
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased').to(device)

# Load the dataset (labeled and unlabeled text data)
data = pd.read_csv(config['data_file_binary'])
unlabeled_data = pd.read_csv(config['unlabeled_data_file_binary'].format(game_venue=game_venue, game_name=game_name))
unlabeled_data = unlabeled_data[15:]

# Extract text and labels (for labeled data)
X_labeled_text = data['Reviews'].tolist()
y_labeled = data['Compared Labels'].tolist()

# Extract text from the unlabeled dataset
unlabeled_data = unlabeled_data[unlabeled_data[f'{venue_name}'].apply(lambda x: isinstance(x, str))]
X_unlabeled_text = unlabeled_data[f'{venue_name}'].tolist()

# Split the labeled data into training and test sets
X_train_text, X_test_text, y_train, y_test = train_test_split(X_labeled_text, y_labeled, test_size=split_ratio, random_state=42)

print("Data Insights!")
print()
print(f"labeled data: {len(X_labeled_text)} \t unlabeled data: {len(X_unlabeled_text)} \t total data: {len(X_unlabeled_text)+len(X_labeled_text)}")
print(f"labeled split: {split_ratio} \t train data: {len(X_train_text)} \t test data: {len(X_test_text)}")

print(f"total data for training: {len(X_unlabeled_text)+len(X_train_text)}")
print(f"total data for testing: {len(X_test_text)}")

# Convert both labeled and unlabeled text to BERT embeddings in batches
X_train_embeddings = get_bert_embeddings_in_batches(X_train_text, model, tokenizer, device, batch_size=batch_size)
X_test_embeddings = get_bert_embeddings_in_batches(X_test_text, model, tokenizer, device, batch_size=batch_size)
X_unlabeled_embeddings = get_bert_embeddings_in_batches(X_unlabeled_text, model, tokenizer, device, batch_size=batch_size)

# Combine labeled and unlabeled embeddings
X_combined_embeddings = np.vstack([X_train_embeddings, X_unlabeled_embeddings])

# Prepare the label vector for Label Propagation
# Labels for unlabeled data should be set to -1
y_unlabeled = np.full(len(X_unlabeled_text), -1)

# Combine labeled and unlabeled labels
y_combined = np.concatenate([y_train, y_unlabeled])

# Initialize Label Propagation model for binary classification
label_propagation = LabelPropagation()

# Use GridSearchCV to tune the hyperparameters
grid_search = GridSearchCV(label_propagation, param_grid, scoring='accuracy', cv=3, verbose=3)

# Fit GridSearchCV on the training data (training set + unlabeled data)
print("Tuning hyperparameters with GridSearchCV...")
grid_search.fit(X_combined_embeddings, y_combined)

# Get the best model after hyperparameter tuning
best_label_propagation = grid_search.best_estimator_
print("Best parameters found by GridSearchCV:", grid_search.best_params_)

# Predict the labels for the test set
y_pred_test = best_label_propagation.predict(X_test_embeddings)

# Evaluate the model using accuracy, precision, and recall
accuracy = accuracy_score(y_test, y_pred_test)
precision = precision_score(y_test, y_pred_test)
recall = recall_score(y_test, y_pred_test)
f1 = f1_score(y_test, y_pred_test)

tn, fp, fn, tp = confusion_matrix(y_test, y_pred_test).ravel()

tpr = recall
fpr = fp / (fp + tn)
tnr = tn / (tn + fp)
fnr = fn / (fn + tp)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall (TPR): {recall:.4f}")
print(f"F1_score: {f1:.4f}")
print(f"False Positive Rate (FPR): {fpr:.4f}")
print(f"True Negative Rate (TNR): {tnr:.4f}")
print(f"False Negative Rate (FNR): {fnr:.4f}")


# PREDICT IN BATCHES IF THE CPU AND MEMORY IS NOT ENOUGH
# Predict the labels for the unlabeled data
y_pred_unlabeled = predict_in_batches(best_label_propagation, X_unlabeled_embeddings, batch_size=batch_size)

# Count how many reviews are labeled as 0 and how many as 1
unique, counts = np.unique(y_pred_unlabeled, return_counts=True)
label_counts = dict(zip(unique, counts))

print(f"Total number of unlabeled samples: {len(X_unlabeled_embeddings)}")
print(f"Number of reviews labeled as 0: {label_counts.get(0, 0)}")
print(f"Number of reviews labeled as 1: {label_counts.get(1, 0)}")

# Output the predicted labels for the unlabeled data
unlabeled_data['label'] = y_pred_unlabeled
print(unlabeled_data[[f'{venue_name}', 'label']])

if os.path.exists(file_path):
    # If the file exists, delete it
    os.remove(file_path)
    print(f"'{file_path}' file found and deleted.")

# Save the updated DataFrame back to the same CSV file
unlabeled_data.to_csv(file_path, index=False)
print("Updated CSV file with predicted labels saved.")

# Save metrics to a text file
with open(txt_file_name, 'w') as f:
    # f.write("Parameters: gamma= 10, kernel= 'knn', max_iter= 1000, n_neighbors= 7, tol= 0.0001\n\n")
    f.write(f"Best parameters found by GridSearchCV: {grid_search.best_params_}\n")
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall (TPR): {recall:.4f}\n")
    f.write(f"F1-score: {f1:.4f}\n")
    f.write(f"False Positive Rate (FPR): {fpr:.4f}\n")
    f.write(f"True Negative Rate (TNR): {tnr:.4f}\n")
    f.write(f"False Negative Rate (FNR): {fnr:.4f}\n\n")
    f.write(f"Total number of unlabeled samples: {len(X_unlabeled_embeddings)}\n")
    f.write(f"Number of reviews labeled as non-dark pattern: {label_counts.get(0, 0)}\n")
    f.write(f"Number of reviews labeled as dark pattern: {label_counts.get(1, 0)}\n")

print(f"Evaluation metrics saved to '{txt_file_name}'.")



