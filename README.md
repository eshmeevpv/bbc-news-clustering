# Topic modeling and classification of BBC news articles

[Text experiments](bbc-news.ipynb) · [Full coursework notebook](homework-practice-10-unsupervised1.ipynb)

How much information about an article's editorial category survives when the text is reduced to a small set of topic probabilities? This experiment compares three representations of articles from the [BBC News Archive](https://www.kaggle.com/datasets/hgultekin/bbcnewsarchive) for 2004–2005.

Each article combines its headline and body. The preprocessing pipeline lowercases and tokenizes the text, lemmatizes words and removes stop words using NLTK. The classifier stays the same throughout the comparison. Logistic regression takes either TF-IDF weights, topic probabilities from latent Dirichlet allocation (LDA), or distances to K-means centroids.

## How much does the classifier gain from labeled data?

A stratified split reserved 20% of the articles for testing. In the first experiment, the classifier used labels for all remaining articles. In the second, only 5% of the remaining articles supplied labels for fitting the classifier. Another 65% contributed unlabeled text to the feature representations, and the final 30% formed the validation set for hyperparameter selection.

| Features | Test accuracy with all training labels | Test accuracy with 5% of training labels |
| --- | ---: | ---: |
| TF-IDF weights | 98.88% | 93.03% |
| LDA topic probabilities | 96.40% | 91.91% |
| Distances to K-means centroids | 84.49% | 77.98% |

TF-IDF achieved the highest accuracy in both experiments. Its lead over LDA narrowed from **2.48 to 1.12 percentage points** when fewer labels were available. The second experiment also introduced hyperparameter tuning, so the change in accuracy reflects both the labeling budget and the training procedure.

## How closely did the clusters match the BBC categories?

Task 5 set the number of clusters equal to the number of editorial categories and compared the assignments with the BBC labels across the full corpus. On TF-IDF vectors, K-means scored **0.744 B-Cubed F1** and spectral clustering scored **0.683**. Task 6 fitted both models again for a comparison with an autoencoder, which accounts for the different scores in that section.

## Materials

This study forms part of Assignment 10 of the *Machine Learning* course at HSE University's Faculty of Computer Science. The shorter notebook retains the numerical results and the code that generates word clouds. The full notebook includes the plots and a separate study of bus stops in Moscow. The published version omits a personal reflection unrelated to the experiments.

The text sections use `bbc-news-data.csv`, whose path appears at the start of Part 2. The main dependencies are pandas, NumPy, scikit-learn, NLTK, WordCloud and Matplotlib. The autoencoder experiment also uses TensorFlow and UMAP. The shorter notebook runs independently of the transport dataset.
