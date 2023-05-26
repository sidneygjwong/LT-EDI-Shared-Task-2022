# Language Technology for Equality, Diversity and Inclusion (LTEDI)

Participants will be provided with sentences in comment, extracted from social. Given a comments, a system must predict whether or not it contains any form of homophobia/transphobia. The seed data for this task is the Homophobia/Transphobia Detection dataset [1], a collection of comments from social media. The comments are manually annotated to show  whether the text contains homophobia/transphobia.

This is a comment / post level classification task. Given a Youtube comment, the systems submitted by the participants should classify it'. The participants will be provided development, training and test dataset in English, Spanish, Hindi, Tamil, and Malayalam. This is the first shared task on Homophobia/Transphobia Detection.

Source: https://codalab.lisn.upsaclay.fr/competitions/11077

## Background

The objective of this shared task is to create a multiclass classification model. There are five three-class language conditions (English, Hindi, Malayalam, Spanish, and Tamil) and three seven-class language conditions (English, Malayalam, Hindi).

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

Once we have read in the training and validation data to our local environment, we can split the data using the following defined function to create a separate training and validation set for each of the language conditions (such as English, Hindi, Malayalam, Spanish, and Tamil) and their respective categories (such as the three and seven labels).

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
We can train the classification task on the pre-trained language model (PLM) with the following function.
 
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
 
 We can evaluate the effectiveness of the PLM with the following line of code:
 
 ```
 result, model_outputs, wrong_predictions = model.eval_model(dev)
 ```
 
As we intend to improve the accuracy of the PLM, we will need to fine-tune the PLM with additional data. Firstly, we download the unprocessed twitter data from DropBox to a local folder. In this case, we will only use one year's worth of data (2021). We also filter the data set for tweets originating in India.
 
```
def filter_data(path):

    import os
    import pandas as pd
    from tqdm import tqdm
    import re
    
    dirs = os.listdir(os.path.join(path, '!Original'))

    new_path = os.path.join(path, 'india')

    if not os.path.exists(new_path):
        os.makedirs(new_path)

    for file in tqdm(dirs, total=len(dirs)):

        file_path = os.path.join(path, '!Original', file)
        tw = pd.read_csv(file_path, compression = 'gzip', low_memory=False)
        sub = tw[(tw.Country == "in")]

        k = re.sub('[^0-9]', '', file)
        name = f"data-{k}.csv"

        file_name = os.path.join(path, 'india', name)
        sub.to_csv(file_name, encoding='utf-8-sig', index=False)
```

Once we have filtered the data to a more manageable data set, will process and clean the twitter data.

```
def process_data(path):

    import os
    import pandas as pd
    from langdetect import detect, DetectorFactory
    from tqdm import tqdm
    import re

    dirs = os.listdir(os.path.join(path, 'india'))

    new_path = os.path.join(path, 'finetune')

    if not os.path.exists(new_path):
        os.makedirs(new_path)

    for file in tqdm(dirs, total=len(dirs)):

        DetectorFactory.seed = 42

        file_path = os.path.join(path, 'india', file)
        tw = pd.read_csv(file_path, sep=',')

        mask = tw['Text'].str.contains('@', na=False)
        tw = tw[~mask]

        tw = tw.loc[tw["Text"].str.len() >= 50]

        def detect_my(text):
            try:
                return detect(text)
            except:
                return 'unknown'

        d = []

        for index, row in tqdm(tw.iterrows(), total=tw.shape[0]):

            replacements = [
                (r"#[A-Za-z0-9_]+", ""),
                (r"http\S+", ""),
                (r"www.\S+", ""),
                ("^\s+", ""),
                (r"[\?\.\!]+(?=[\?\.\!])", ""),
                (" +", " "),
                (" &amp", "")
            ]

            text = row['Text']

            for old, new in replacements:
                text = re.sub(old, new, text)

            if len(text) >= 50:
                lang = detect_my(text)
            else:
                lang = 'unknown'

            d.append(
                {   
                    'City': row['City'],
                    'Geohash': row['Geohash'],
                    'Lang': row['Lang'],
                    'Langid': lang,
                    'Text': text
                }
            )

        d = pd.DataFrame(d)
        d = d.drop_duplicates()
        d = d.loc[d["Langid"] != 'unknown']
        d = d.loc[d["Langid"].isin(['en', 'es', 'hi', 'ml', 'ta'])]

        k = re.sub('[^0-9]', '', file)
        name = f"finetune-{k}.csv"

        file_name = os.path.join(path, 'finetune', name)
        d.to_csv(file_name, encoding='utf-8-sig', index=False)
```

At this stage this loop is still running, but once we have this data we will also create some simulated language data by transliterating the Hindi, Malayalam, and Tamil scripts using the `IndicNLP-Transliteration` package from `AI4Bharat`.

Once this is done, we will retrain `XLM-RoBERTa` for each of the language conditions with this training data using the following code:

```
def retrain_plm(path, file):

    """Retrain XLM-RoBERTa with social media language"""
    
    file = r'{}'.format(path)
    
    from transformers import XLMRobertaTokenizer, XLMRobertaForMaskedLM

    tokenizer = XLMRobertaTokenizer.from_pretrained('xlm-roberta-base')
    model = XLMRobertaForMaskedLM.from_pretrained('xlm-roberta-base')
    
    from transformers import LineByLineTextDataset

    dataset = LineByLineTextDataset(
        tokenizer=tokenizer,
        file_path=file,
        block_size=512,
    )
    
    from transformers import DataCollatorForLanguageModeling

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer, mlm=True, mlm_probability=0.15
    )
    
    from transformers import Trainer, TrainingArguments

    training_args = TrainingArguments(
        output_dir="./roberta-retrained",
        overwrite_output_dir=True,
        num_train_epochs=8,
        per_device_train_batch_size=48,
        save_steps=500,
        save_total_limit=2,
        seed=1
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        data_collator=data_collator,
        train_dataset=dataset
    )
    
    trainer.train()
    trainer.save_model("./roberta-retrained")
```

Another modification we are making upsample the training data in order to reduce class imbalance. Due to the limited number of instances for some classes, we will combine the training and validation data. We will insert random words and inject random characters to increase the number of instances using the following functions:

```
import pandas as pd
import os
import random
import string
import numpy as np
from simpletransformers.classification import ClassificationModel

# Random insertion function
def random_insertion(sentence, p=1/3):
    words = sentence.split()
    n = int(len(words) * p)
    words_to_augment = np.random.choice(words, n)
    
    for i, word in enumerate(words):
        if word in words_to_augment and len(word) > 3:
            char = random.choice(string.ascii_letters)
            index = random.randint(0, len(word))
            words[i] = word[:index] + char + word[index:]
            
    return ' '.join(words)

# Data augmentation function
def augment_text(df, augment_function):
    df_sample_1 = df[df['labels'].isin([1, 2])].copy()
    df_sample_2 = df_sample_1.copy()
    
    df_sample_1['text'] = df_sample_1['text'].apply(augment_function)
    df_sample_2['text'] = df_sample_2['text'].apply(augment_function)
    
    df_augmented = pd.concat([df, df_sample_1, df_sample_2])
    return df_augmented
```

Once we have the fine-tuned PLMs and the modified training data, we will train the classification task too see if there's an improvement on the evaluation metrics.
 
## Major Milestones

* Retrieve baseline measures for all conditions with XLM-Roberta with the same parameters.
* Retrain XLM-Roberta with social language media data.
* Retrieve measures for all conditions with retrained XLM-Roberta.
* Submit .tsv file to Codalab

## References

- Chakravarthi, B. R., Priyadharshini, R., Ponnusamy, R., Kumaresan, P. K., Sampath, K., Thenmozhi, D., ... & McCrae, J. P. (2021). Dataset for identification of homophobia and transophobia in multilingual YouTube comments. arXiv preprint arXiv:2109.00227.
- Chakravarthi, B. R., Priyadharshini, R., Durairaj, T., McCrae, J. P., Buitelaar, P., Kumaresan, P., & Ponnusamy, R. (2022, May). Overview of the shared task on homophobia and transphobia detection in social media comments. In Proceedings of the Second Workshop on Language Technology for Equality, Diversity and Inclusion (pp. 369-377).
- Maimaitituoheti, A. (2022, May). ABLIMET@ LT-EDI-ACL2022: A RoBERTa based Approach for Homophobia/Transphobia Detection in Social Media. In Proceedings of the Second Workshop on Language Technology for Equality, Diversity and Inclusion (pp. 155-160).
