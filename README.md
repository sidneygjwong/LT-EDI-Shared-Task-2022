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

Instead of using individual PLMs for each language condition, we use XLM-RoBERTa and with social media language data from Twitter (or Common Crawl) and using the same hyperparameters to test whether fine-tuning for register increases accuracy as measured by F1.
Workflow
Retrieve baseline measures for the English and Tamil conditions with the same parameters.
Retrieve baseline measures for all conditions with XLM-Roberta with the same parameters.
Retrain XLM-Roberta with social language media data.
Retrieve measures for all conditions with retrained XLM-Roberta.

## For Discussion

Should we use the same
Should we pre-process the data (e.g., remove emojis and extra spaces)?

## References

Chakravarthi, B. R., Priyadharshini, R., Ponnusamy, R., Kumaresan, P. K., Sampath, K., Thenmozhi, D., ... & McCrae, J. P. (2021). Dataset for identification of homophobia and transophobia in multilingual YouTube comments. arXiv preprint arXiv:2109.00227.
Chakravarthi, B. R., Priyadharshini, R., Durairaj, T., McCrae, J. P., Buitelaar, P., Kumaresan, P., & Ponnusamy, R. (2022, May). Overview of the shared task on homophobia and transphobia detection in social media comments. In Proceedings of the Second Workshop on Language Technology for Equality, Diversity and Inclusion (pp. 369-377).
Maimaitituoheti, A. (2022, May). ABLIMET@ LT-EDI-ACL2022: A RoBERTa based Approach for Homophobia/Transphobia Detection in Social Media. In Proceedings of the Second Workshop on Language Technology for Equality, Diversity and Inclusion (pp. 155-160).
