import os
import pandas as pd

# data preprocessing
def preprocess_multilabel_cls_data(data_path, output_path):
    if os.path.isfile(output_path):
        print(f"The labelled dataset preprocessed file '{output_path}' exists.")
    else:
        df = pd.read_csv(data_path)

        # Clean up the labels by splitting the 'Labels' column into a list of labels, and strip spaces
        df['Labels'] = df['Labels'].str.split(',').apply(lambda x: [item.strip() for item in x])

        # Get a sorted list of unique labels from all rows, accounting for stray whitespace
        all_labels = sorted(set(label for sublist in df['Labels'] for label in sublist))

        # Create a binary column for each label
        for label in all_labels:
            # Apply a lambda function to check if the label is in the 'Labels' list for each row
            df[label] = df['Labels'].apply(lambda labels: 1 if label in labels else 0)

        # Drop the original 'Labels' column if it's no longer needed, or keep it if you prefer
        df.drop('Labels', axis=1, inplace=True)

        # Save the transformed data back to a CSV file
        df.to_csv(output_path, index=False)

def preprocess_impacts_multi_cls_data(data_path, output_path):
    if os.path.isfile(output_path):
        print(f"The labelled dataset preprocessed file '{output_path}' exists.")
    else:
        df = pd.read_csv(data_path)

        # Ensure 'Impacts' is split correctly into lists if it's a string
        df['Impacts'] = df['Impacts'].apply(lambda x: [item.strip() for item in x.split(',')] if isinstance(x, str) else ["not_applicable"])

        # Get a sorted list of unique labels from all rows, accounting for stray whitespace and non-list entries
        all_labels = sorted(set(label for sublist in df['Impacts'] if isinstance(sublist, list) for label in sublist))

        # Create a binary column for each label
        for label in all_labels:
            # Apply a lambda function to check if the label is in the 'Impacts' list for each row
            df[label] = df['Impacts'].apply(lambda labels: 1 if isinstance(labels, list) and label in labels else 0)

        # Drop the original 'Impacts' column if it's no longer needed, or keep it if you prefer
        df.drop('Impacts', axis=1, inplace=True)

        # Save the transformed data back to a CSV file
        df.to_csv(output_path, index=False)


if __name__ == "__main__":
    preprocess_multilabel_cls_data(data_path="../data/Reviews_rawdata/multi-class-clean.csv",
                                   output_path="../data/Reviews_rawdata/multi-class-binary.csv")
    
    preprocess_impacts_multi_cls_data(data_path="../data/Reviews_rawdata/impacts.csv",
                                   output_path="../data/Reviews_rawdata/binary_impacts_test.csv")
    


