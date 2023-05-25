# Language Technology for Equality, Diversity and Inclusion (LTED)

## Background

There are two objectives in the current shared task, to create a multiclass classification model. There are five three-class language conditions (English, Hindi, Malayalam, Spanish, and Tamil) and three seven-class language conditions (English, Malayalam, Hindi).

The previous shared task was a three-class multiclass classification model for the following language conditions: English, Tamil, and English-Tamil.

The best performing model ranked by the F1 score was a transformer based roBERTa model with the following parameters (Maimaitituoheti, 2022):

* transformer-based model
* RoBERTa-base for English and Tamil-RoBERTa for Tamil and English-Tamil as the pre-trained language model (PLM)
* max data length was 128 for English and 192 for Tamil and English-Tamil
* up-sampling to reduce class imbalance
* loss function was cross-entropy with pytorch
* Adamw as optimiser
* 8 epochs

The results found that English had high accuracy while Tamil and English-Tamil conditions had low accuracy.

## Proposed Methodology

Instead of using individual PLMs for each language condition, we use XLM-RoBERTa and with social media language data Twitter and using the same hyperparameters to test whether fine-tuning for register increases accuracy as measured by F1.



## Example Code

We will use the following code to read the annotated training (`train`) and validation (`dev`) sets provided by the organisers. We have included the training and development data in this GitHub repository.

```
def read_data(path):

    """Read and clean data"""

    import os
    import pandas as pd
    import numpy as np

    folder = os.listdir(r'{}'.format(path))    
    
    dfs = []

    for f in folder:
    
        base_dir = r'{}'.format(path)
        file = os.path.join(base_dir, f)
        
        if '7' in f:
            data = pd.read_csv(file, index_col=None, header=None, skiprows=[0]).dropna()
            data = data.rename({0:'text',1:'labels'}, axis=1)
        elif 'spanish' in f:
            data = pd.read_csv(file, index_col=0, header=None, skiprows=[0]).reset_index(drop=True)
            data = data.replace({'labels' : {
                'Transphobic':'Transphobia',
                'Homophobic':'Homophobia'}})
            data = data.rename({1:'text',2:'labels'}, axis=1)
            data['labels'] = data['labels'].fillna('Non-anti-LGBT+ content')
        else:
            data = pd.read_csv(file, index_col=0, header=None, skiprows=[0])
            data = data.rename({1:'text',2:'labels'}, axis=1)
            
        data = pd.DataFrame(data)
        data['file'] = f
        data['file'] = data.file.replace({'spanish':'spa_3'}, regex=True)
        dfs.append(data)
        
        df = pd.concat(dfs)
        
    return df
```

Once we have read in the training and validation data to our local environment, we can split the data using the following defined function to create a separate training and validation set for each of the language conditions and their respective categories (i.e., three and seven labels).

```
def split_data(df, condition):

    """Create train and dev set"""
    
    import numpy as np
    from datasets import Dataset, DatasetDict
        
    keep = [condition]
    df = df[df.file.str.contains('|'.join(keep))]
        
    keys = np.unique(df['labels'])
    values = np.arange(len(keys))
        
    dic = dict(zip(keys, values))
        
    df = df.replace({"labels": dic})
    
    mask = df['file'].str.contains('train')
    train, dev = df[mask].drop('file', axis=1), df[~mask].drop('file', axis=1)
        
    return train, dev
 ```
 We can train the classification task with the following function and evaluate the accuracy of the language.
 
 ```
 def run_model(model_name, train, plm, path):

    """Run XLM-RoBERTa Multi-Class Classification Model"""
    
    import os
    import numpy as np
    from simpletransformers.classification import ClassificationModel
    
    base_dir = r'{}'.format(path)
    new_path = os.path.join(base_dir, model_name)
    
    if not os.path.exists(new_path):
        os.makedirs(new_path)
    
    n = len(np.unique(train['labels']))
    
    model_args = {
        "num_train_epochs": 8,
        "optimizer": "AdamW",
    }

    model = ClassificationModel('xlmroberta', plm, num_labels=n, use_cuda=False, args=model_args)
    model.train_model(train)
 ```
## Major Milestones

* Retrieve baseline measures for all conditions with XLM-Roberta with the same parameters.
* Retrain XLM-Roberta with social language media data.
* Retrieve measures for all conditions with retrained XLM-Roberta.
* Submit .tsv file to Codalab

## References

- Chakravarthi, B. R., Priyadharshini, R., Ponnusamy, R., Kumaresan, P. K., Sampath, K., Thenmozhi, D., ... & McCrae, J. P. (2021). Dataset for identification of homophobia and transophobia in multilingual YouTube comments. arXiv preprint arXiv:2109.00227.
- Chakravarthi, B. R., Priyadharshini, R., Durairaj, T., McCrae, J. P., Buitelaar, P., Kumaresan, P., & Ponnusamy, R. (2022, May). Overview of the shared task on homophobia and transphobia detection in social media comments. In Proceedings of the Second Workshop on Language Technology for Equality, Diversity and Inclusion (pp. 369-377).
- Maimaitituoheti, A. (2022, May). ABLIMET@ LT-EDI-ACL2022: A RoBERTa based Approach for Homophobia/Transphobia Detection in Social Media. In Proceedings of the Second Workshop on Language Technology for Equality, Diversity and Inclusion (pp. 155-160).
