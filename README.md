## Project Structure

```
bharat_law/
├── README.md
├── Report.pdf
├── create_training_data.py
├── EDA.ipynb
├── Rule_Classifier.ipynb
├── TF_IDF.ipynb (Logistic Regression + SVM)
├── BERT_Model.ipynb
├── data/
│   ├── intent_training_data.jsonl
│   ├── synthetic_intent_data.jsonl
│   ├── synthetic_intent_data_1.jsonl
│   ├── synthetic_data_creation_prompt.json
│   └── generation_progress.json
├── bert_train_results/
│   ├── best_model/
│   ├── checkpoint-800/
│   ├── bert_confusion_matrix.png
│   └── bert_loss_curve.png
├── tfidf/
│   ├── lr/
│   ├── svm/
│   └── model_comparison.png
├── rule_based/
│   ├── classifier_rules.json
│   └── confusion_matrix.png
└── Report/
    ├── Report.md
```

## File Descriptions

### create_training_data.py
This code generates synthetic training data for legal intent classification.

Main features:
- Uses Google's Gemini models (gemini-2.5-pro and gemini-2.5-flash) to create new questions.
- Loads original data from intent_training_data.jsonl and identifies 15 intent classes.
- Generates challenging, ambiguous questions using few-shot prompting with random examples.
- Runs in parallel with 100 workers to create batches of 10 samples each.
- Targets 10,000 total samples, saved to synthetic_intent_data.jsonl.
- Handles rate limits by switching models and saves progress to resume if stopped.
- Includes validation and error handling for responses.

Requirements:
- Python 3.x
- google-generativeai library
- Google API credentials in key.json

Files:
- Input: data/intent_training_data.jsonl (original data), data/synthetic_data_creation_prompt.json (prompt config)
- Output: data/synthetic_intent_data.jsonl (generated data)
- Progress: data/generation_progress.json (to resume)

How to run:
1. Set up Google API credentials in key.json
2. Install dependencies: pip install google-generativeai
3. Run the script: python create_training_data.py

### EDA.ipynb
This notebook performs exploratory data analysis on legal intent classification data.

Main analysis sections:
1. Data Loading: Loads original and synthetic training data from JSONL files and combines them.

2. Basic Statistics: 
   - Shows example data records
   - Displays all unique intent classes
   - Creates bar chart of intent distribution

3. Text Analysis:
   - Plots common n-grams (2-3 word sequences) for each intent
   - Generates word clouds to visualize frequent words per intent

4. Text Length Analysis:
   - Box plots showing question length distribution by intent
   - Statistics: mean, median, min, max word counts per intent

5. Linguistic Features:
   - Checks for question marks, WH-words (what, who, where, etc)
   - Detects section references and act names
   - Identifies legal terms (penalty, provision, jurisdiction, etc)
   - Finds comparison language and time references
   - Shows feature distribution across intents

6. Intent Confusion Analysis:
   - Calculates vocabulary overlap using Jaccard similarity
   - Creates heatmap showing which intents have similar vocabulary
   - Identifies intent pairs most likely to be confused

7. Discriminative Keywords:
   - Uses TF-IDF to find words specific to each intent
   - Shows keywords that best distinguish each intent class
   - Visualizes top keywords for all intents

8. BERT Tokenization:
   - Analyzes token length distribution using BERT tokenizer
   - Shows histogram and box plot of token counts
   - Prints statistics: mean, median, min, max token lengths

Requirements:
- pandas, matplotlib, seaborn
- scikit-learn, wordcloud
- transformers (for BERT tokenizer)
- jupyter notebook

### Rule_Classifier.ipynb
This notebook builds a rule-based classifier for legal intent classification.

Main sections:

1. Data Loading and Preparation:
   - Loads training, validation, and test data
   - Splits data into 70% train, 15% validation, 15% test
   - Creates label mappings for 15 intent classes

2. Feature Extraction:
   - Extracts keywords, bigrams, and trigrams from questions
   - Removes stop words and punctuation
   - Creates frequency counts for each intent

3. Specificity Scoring:
   - Calculates TF-IDF scores for keywords, bigrams, and trigrams
   - Uses term frequency and inverse document frequency
   - Measures how specific each term is to each intent

4. Discriminative Keywords Analysis:
   - Uses TF-IDF vectorizer to find discriminative keywords for each intent
   - Generates rules and patterns based on top keywords
   - Creates bar chart showing top keywords for each intent

5. Rule-Based Classifier:
   - Implements RuleBasedClassifier class
   - Uses pattern matching for strong signals
   - Scores intents based on keyword, bigram, and trigram matches
   - Provides predictions with confidence scores
   - Outputs top 3 predictions with probabilities

6. Evaluation:
   - Calculates accuracy, precision, recall, and F1-score on validation data
   - Tests on test data and generates per-class metrics
   - Creates confusion matrix heatmap
   - Identifies most confused intent pairs
   - Generates classification report

7. Results:
   - Saves classifier rules to JSON file (label mappings and patterns)
   - Tests with example questions
   - Shows predictions with confidence levels

Requirements:
- numpy, pandas, matplotlib, seaborn
- scikit-learn (for TF-IDF vectorizer and metrics)
- re (regular expressions)
- json
- jupyter notebook

### TF_IDF.ipynb
This notebook builds TF-IDF based machine learning classifiers (Logistic Regression and SVM) for legal intent classification.

Main sections:

1. Data Loading and Preparation:
   - Loads training, validation, and test data
   - Splits data into 70% train, 15% validation, 15% test
   - Creates label mappings for 15 intent classes
   - Combines question, act name, and section reference for text

2. TF-IDF Vectorization:
   - Tests 3 TF-IDF configurations:
     - Unigram + Bigram (1-2 words)
     - Unigram only (1 word)
     - Trigram (1-3 words)
   - Compares validation scores to select best configuration
   - Uses sublinear TF scaling, English stop words, and feature limits

3. Logistic Regression Model:
   - Hyperparameter tuning with GridSearchCV (C, penalty, solver)
   - Trains with balanced class weights
   - Evaluates on validation and test sets
   - Calculates accuracy, precision, recall, F1-score
   - Generates per-class metrics and confusion matrix

4. Random Baseline:
   - Stratified random classifier for comparison
   - Measures baseline performance

5. SVM Model:
   - Hyperparameter tuning with GridSearchCV (C, kernel, gamma)
   - Trains SVM with balanced class weights
   - Evaluates on validation and test sets
   - Generates per-class metrics and confusion matrix
   - Generates predictions with probabilities

6. Model Comparison:
   - Compares Random Baseline vs Logistic Regression vs SVM
   - Shows test accuracy and macro F1 scores
   - Creates bar charts for visual comparison

7. Error Analysis:
   - Identifies most confused intent pairs
   - Generates detailed classification reports
   - Creates confusion matrix heatmaps

8. Inference:
   - Loads trained models and vectorizers
   - Makes predictions on example questions
   - Returns top 3 predictions with confidence scores

9. Model Saving:
   - Saves models and vectorizers to pickle files
   - Saves label mappings to JSON files

Requirements:
- numpy, pandas, matplotlib, seaborn
- scikit-learn (TfidfVectorizer, LogisticRegression, SVC, GridSearchCV)
- pickle, json
- jupyter notebook

### BERT_Model.ipynb
This notebook trains and evaluates a BERT-based deep learning model for legal intent classification.

Main sections:

1. Data Loading and Preparation:
   - Loads training, validation, and test data
   - Splits data into 70% train, 15% validation, 15% test
   - Creates label mappings for 15 intent classes
   - Combines question, act name, and section reference for text

2. Token Length Analysis:
   - Computes token lengths using BERT tokenizer
   - Analyzes distribution of token counts
   - Shows mean, median, 95th and 99th percentiles
   - Uses max_length of 128 tokens for all samples

3. Data Tokenization:
   - Tokenizes text using google-bert/bert-base-uncased tokenizer
   - Applies truncation and padding to max_length=128
   - Converts datasets to PyTorch tensors
   - Prepares input_ids and attention_mask

4. Model Setup:
   - Loads pre-trained BERT model from HuggingFace
   - Configures for 15-class sequence classification
   - Moves model to GPU if available
   - Sets up label2id and id2label mappings

5. Training Configuration:
   - 5 epochs of training
   - Batch size: 32 (train and eval)
   - Learning rate: 2e-5
   - Evaluation every 50 steps
   - Saves best model based on eval loss
   - Uses mixed precision training (fp16)
   - Gradient checkpointing enabled

6. Pre-training Evaluation:
   - Evaluates untrained BERT model on validation and test sets
   - Records baseline accuracy and F1-score

7. Training:
   - Trains model using HuggingFace Trainer
   - Plots training and evaluation loss curves
   - Uses compute_metrics for accuracy, F1, precision, recall

8. Post-training Evaluation:
   - Evaluates on validation set with per-class metrics
   - Evaluates on test set with per-class metrics
   - Creates confusion matrix heatmap
   - Generates classification report

9. Error Analysis:
   - Identifies top 10 most confused intent pairs
   - Shows per-class error rates and misclassifications
   - Displays most common misclassification targets

10. Model Saving:
    - Saves best trained model to bert_train_results/best_model
    - Saves tokenizer configuration
    - Saves label mappings to JSON

11. Inference:
    - Loads model and tokenizer for inference
    - Makes predictions on example questions
    - Returns top 3 predictions with confidence scores
    - Returns softmax probabilities

Requirements:
- torch, transformers, datasets
- numpy, pandas, matplotlib, seaborn
- scikit-learn (for metrics and classification_report)
- json
- GPU recommended (CUDA support)
- jupyter notebook