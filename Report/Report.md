# Intent Classification for Legal Question-Answering System

## Summary

This report describes the complete work done to build an intent classification system for legal questions. The project built three different types of models to classify user questions into 15 predefined intent categories. The dataset was expanded from original training data to 21,505 samples using synthetic data generation. All three approaches were tested and compared. 

**The BERT-based model performed best with 95.29% accuracy on the test set**, followed by TF-IDF with Logistic Regression (92.87%) and TF-IDF with SVM (92.19%). The rule-based classifier achieved 66.18% accuracy, serving as a simple baseline.

## Dataset Preparation and Expansion

### Original Dataset

The project started with an original dataset stored in JSONL format (`intent_training_data.jsonl`). Each record in the dataset contains:
- `question`: The legal question text
- `intent`: One of 15 predefined intent categories
- `act_name`: Optional field for the legal act name
- `section_ref`: Optional field for section reference

### Synthetic Data Generation

To expand the training data, a Python script (`create_training_data.py`) was written to generate synthetic legal questions using Google's Gemini models (gemini-2.5-pro and gemini-2.5-flash). The generation process included:

**Key Features of the Generation Script:**
- Used multiple Gemini models with rate limiting (100 requests per minute per model)
- Generated 10 samples per request with 100 parallel workers
- Target of 10,000 synthetic samples
- Progress tracking to resume from interruptions
- Few-shot learning by selecting random examples (2-5) from original data

**Generation Strategy:**

The prompt instructed the AI models to create challenging and ambiguous questions that are difficult to classify, not simple or obvious ones. Questions were designed to:
- Have multiple legal aspects that could fit different intents
- Include edge cases between similar intent categories
- Cover all 15 intent classes evenly
- Use diverse Indian Acts and regulations

**Final Dataset:**

After generation, the complete dataset had:
- **Total samples**: 21,505
- **Original data**: From `intent_training_data.jsonl`
- **Synthetic data**: From `synthetic_intent_data.jsonl` and `synthetic_intent_data_1.jsonl`

### Intent Categories

The 15 intent categories with their sample counts are:

| Intent Class | Number of Samples |
|---|---|
| amendment_history | 1,316 |
| case_interpretation | 1,995 |
| compare_provisions | 1,067 |
| compliance_checklist | 1,772 |
| cross_act_relation | 2,059 |
| definitions_lookup | 551 |
| delegated_legislation | 1,278 |
| exceptions_defences | 1,718 |
| forms_format_drafting | 625 |
| jurisdiction_applicability | 1,574 |
| penalties_remedies | 1,744 |
| procedure | 1,988 |
| read_provision | 1,056 |
| research_open | 895 |
| scope_definition | 1,867 |

The dataset was split into three parts using stratified sampling to maintain intent distribution:
- **Training set**: 15,053 samples (70%)
- **Validation set**: 3,226 samples (15%)
- **Test set**: 3,226 samples (15%)

## Exploratory Data Analysis

### Basic Statistics

The EDA notebook analyzed the complete dataset of 21,505 samples. One example from the dataset shows the structure:
```json
{
  "question": "For an e-commerce platform, what specific compliance actions are mandated under the Consumer Protection (E-commerce) Rules, 2020 to avoid liability?",
  "intent": "compliance_checklist",
  "act_name": "Consumer Protection (E-commerce) Rules, 2020"
}
```

### Distribution Visualizations

The analysis created several visualizations:
1. **Bar chart** showing the count of samples per intent
2. **Common n-grams** (2-3 grams) for each intent using CountVectorizer
3. **Word clouds** for each intent showing frequently used terms

### Question Length Analysis

Analysis of question lengths by word count showed:

| Intent | Mean Words | Median Words | Min | Max |
|---|---|---|---|---|
| amendment_history | 29.31 | 30.00 | 9 | 51 |
| case_interpretation | 32.58 | 33.00 | 9 | 57 |
| compare_provisions | 32.81 | 34.00 | 10 | 60 |
| compliance_checklist | 30.31 | 31.00 | 7 | 51 |
| cross_act_relation | 34.79 | 35.00 | 11 | 64 |
| definitions_lookup | 24.83 | 26.00 | 8 | 49 |
| delegated_legislation | 30.40 | 31.00 | 8 | 52 |
| exceptions_defences | 32.60 | 33.00 | 8 | 60 |
| forms_format_drafting | 30.00 | 32.00 | 9 | 57 |
| jurisdiction_applicability | 34.24 | 34.50 | 9 | 58 |
| penalties_remedies | 30.97 | 31.00 | 10 | 54 |
| procedure | 31.72 | 32.00 | 11 | 67 |
| read_provision | 25.51 | 25.00 | 6 | 48 |
| research_open | 30.72 | 31.00 | 7 | 61 |
| scope_definition | 28.92 | 29.00 | 6 | 56 |

The shortest questions belong to `definitions_lookup` and `read_provision` intents (around 25 words), while `cross_act_relation` and `jurisdiction_applicability` have longer questions (around 34 words).

### Linguistic Features Analysis

The analysis extracted several linguistic features from the questions:

**Feature Analysis Results:**

| Intent | Has ? | Starts WH | Has Section Ref | Has Act Name | Has Legal Terms | Has Comparison | Has Time Ref |
|---|---|---|---|---|---|---|---|
| amendment_history | 22.4% | 19.5% | 97.5% | 97.4% | 15.0% | 1.6% | 93.2% |
| case_interpretation | 54.4% | 44.9% | 89.6% | 82.5% | 8.6% | 6.5% | 10.4% |
| compare_provisions | 20.1% | 12.6% | 98.7% | 94.9% | 28.8% | 97.8% | 7.4% |
| compliance_checklist | 58.5% | 48.8% | 95.1% | 92.9% | 78.8% | 0.4% | 7.3% |
| cross_act_relation | 87.8% | 55.1% | 99.4% | 98.9% | 61.3% | 19.7% | 7.0% |
| definitions_lookup | 87.7% | 69.7% | 98.0% | 96.0% | 7.8% | 4.7% | 5.6% |
| delegated_legislation | 61.8% | 42.7% | 96.2% | 90.9% | 25.7% | 2.5% | 20.3% |
| exceptions_defences | 95.1% | 39.5% | 97.7% | 97.5% | 37.0% | 1.9% | 3.2% |
| forms_format_drafting | 70.9% | 66.1% | 90.9% | 86.6% | 10.1% | 1.9% | 2.9% |
| jurisdiction_applicability | 94.0% | 46.3% | 81.0% | 86.7% | 88.4% | 11.1% | 21.5% |
| penalties_remedies | 94.6% | 67.0% | 98.6% | 97.7% | 32.5% | 1.1% | 4.0% |
| procedure | 45.3% | 37.6% | 93.1% | 89.1% | 13.3% | 0.9% | 2.7% |
| read_provision | 90.0% | 77.8% | 98.8% | 97.4% | 14.7% | 1.3% | 4.0% |
| research_open | 3.6% | 2.0% | 54.7% | 75.2% | 20.8% | 11.1% | 24.6% |
| scope_definition | 56.1% | 37.8% | 98.1% | 98.8% | 7.3% | 6.7% | 8.2% |

**Key Findings:**
- Most intents have very high section references (>90%)
- `compare_provisions` has 97.8% questions with comparison words
- `amendment_history` has 93.2% questions with time-related words
- `definitions_lookup` and `read_provision` have high WH-question starts (69.7% and 77.8%)
- `compliance_checklist` and `jurisdiction_applicability` have high legal term usage (78.8% and 88.4%)

### Vocabulary Overlap Analysis

To identify potential confusion between intents, Jaccard similarity was calculated between intent vocabularies. The top overlapping pairs were:
- `compliance_checklist` ↔ `delegated_legislation`: 0.328
- `cross_act_relation` ↔ `jurisdiction_applicability`: 0.326
- `penalties_remedies` ↔ `procedure`: 0.301

These pairs have significant vocabulary overlap and are expected to be challenging for classification.

### Discriminative Keywords

Using TF-IDF analysis, the most discriminative keywords for each intent were identified. Some examples:

**amendment_history**: trace (0.2163), amendments (0.2004), legislative (0.1627), changes (0.1213), evolution (0.0955)

**case_interpretation**: supreme (0.2102), supreme court (0.2102), court (0.1817), interpretation (0.1135)

**compliance_checklist**: compliance (0.1839), requirements (0.1335), obligations (0.1325), checklist (0.1201)

**definitions_lookup**: defined (0.2076), term (0.2002), definition (0.1853)

**penalties_remedies**: penalties (0.1741), remedies (0.1331), available (0.0934), remedies available (0.0846)

These keywords show clear differentiation between intents and were used to build the rule-based classifier.

### Token Length Analysis

Using BERT tokenizer (bert-base-uncased), token lengths were analyzed:
- **Mean**: 40.09 tokens
- **Median**: 40.00 tokens
- **Min**: 7 tokens
- **Max**: 85 tokens
- **Standard deviation**: 10.18

Based on this analysis, a max token length of 128 was chosen for BERT model training, which covers 95th percentile (69 tokens) with extra buffer.

## Model 1: Rule-Based Classifier

### Approach

A keyword and pattern-based heuristic classifier was built. The approach involved:

1. **Keyword Extraction**: For each intent, keywords were extracted from training data using:
   - Unigrams (single words)
   - Bigrams (2-word phrases)
   - Trigrams (3-word phrases)
   Stop words were removed.

2. **TF-IDF Scoring**: Specificity scores were calculated for each keyword using TF-IDF formula:
   - TF (term frequency) = count of word in intent / total words in intent
   - IDF (inverse document frequency) = log(total intents / (1 + intents containing word))
   - Score = TF × IDF

3. **Discriminative Keywords**: Top 8 discriminative keywords were selected for each intent using TF-IDF difference between intent and other intents.

4. **Pattern Generation**: Regular expression patterns were created based on:
   - Exact keyword matches
   - Common question patterns (what is..., how..., where...)

5. **Classification Logic**: For each question:
   - Calculate pattern match score (+10 if patterns match)
   - Calculate keyword scores using TF-IDF weights
   - Sum scores for each intent
   - Predict intent with highest score

### Results

**Validation Set Performance**:
- Accuracy: 65.93%
- Macro F1: 67.92%
- Macro Precision: 75.52%
- Macro Recall: 65.58%

**Test Set Performance**:
- Accuracy: 66.18%
- Macro F1: 67.59%
- Macro Precision: 74.92%
- Macro Recall: 65.68%

**Per-Class Test Results** (selected intents):

| Intent | Precision | Recall | F1-Score |
|---|---|---|---|
| amendment_history | 0.9162 | 0.7766 | 0.8407 |
| case_interpretation | 0.8635 | 0.7826 | 0.8211 |
| compare_provisions | 0.1667 | 0.7812 | 0.2747 |
| compliance_checklist | 0.8188 | 0.8496 | 0.8339 |
| definitions_lookup | 0.5395 | 0.4940 | 0.5157 |
| delegated_legislation | 0.7315 | 0.8229 | 0.7745 |
| penalties_remedies | 0.8393 | 0.5402 | 0.6573 |

**Observations**:
- Some intents performed well: `amendment_history` (F1: 0.8407), `compliance_checklist` (F1: 0.8339)
- `compare_provisions` had very low precision (0.1667) but high recall (0.7812), indicating many false positives
- Overall performance limited by inability to understand context and semantic meaning

### Understanding Confusion Matrices

A confusion matrix is a table that shows how well a classification model performs. It compares the actual true labels (rows) with the predicted labels (columns).

**How to Read a Confusion Matrix**:
- **Rows**: Represent the true intent labels (what the actual intent was)
- **Columns**: Represent the predicted intent labels (what the model predicted)
- **Diagonal values** (top-left to bottom-right): Correct predictions where true label = predicted label
- **Off-diagonal values**: Incorrect predictions (errors)

**Example**: If you look at row "amendment_history" and column "case_interpretation", the number shows how many times the model predicted "case_interpretation" when the true intent was "amendment_history".

**Good vs Bad Confusion Matrix**:

**Good Confusion Matrix**:
- High numbers on the diagonal (dark colored squares)
- Low numbers off the diagonal (light or zero values)
- Most predictions are correct
- Few misclassifications between different intents

**Bad Confusion Matrix**:
- Low numbers on the diagonal
- High numbers scattered across rows (many misclassifications)
- Model confuses many different intents
- No clear pattern of correct predictions

**Color Coding**:
- Darker colors = Higher number of predictions
- Lighter colors = Lower number of predictions
- In a good matrix, you want to see dark colors only on the diagonal

### Confusion Matrix

![Rule-Based Classifier Confusion Matrix](rule_based_confusion_matrix.png)

The confusion matrix shows the prediction errors for the rule-based classifier on the test set. You can see the diagonal has darker colors, but there are many light-colored off-diagonal elements showing misclassifications, especially for intents like `compare_provisions`, `read_provision`, and `scope_definition`.

## Model 2: TF-IDF + Logistic Regression

### Approach

This model used traditional machine learning with feature engineering:

1. **Text Preprocessing**: Questions were combined with optional `act_name` and `section_ref` fields.

2. **TF-IDF Vectorization**: Multiple configurations were tested:
   - Unigram + Bigram (max 5000 features): Validation F1 = 0.9222
   - Unigram only (max 3000 features): Validation F1 = 0.9265 ✓ **Best**
   - Trigram (max 7000 features): Validation F1 = 0.9128

   The **Unigram only** configuration was selected with:
   - `max_features=3000`
   - `min_df=2`
   - `max_df=0.9`
   - `stop_words='english'`
   - `sublinear_tf=True`

3. **Model Training**: Logistic Regression with hyperparameter tuning using GridSearchCV:
   - Tested C values: [0.1, 1.0, 10.0]
   - Tested solvers: ['lbfgs', 'liblinear']
   - 3-fold cross-validation
   - Best parameters: `C=10.0`, `penalty='l2'`, `solver='liblinear'`
   - Best CV score: 0.9284

4. **Class Balancing**: Used `class_weight='balanced'` to handle class imbalance.

5. **Multi-class Classification**: Logistic Regression automatically handles 15 classes using One-vs-Rest approach:
   - Trains 15 binary classifiers (one per intent)
   - Each classifier predicts probability for its class
   - Final prediction is the class with highest probability

### Results

**Random Baseline Comparison**:

A dummy classifier with stratified random prediction achieved:
- Validation Accuracy: 7.22%
- Validation Macro F1: 6.62%
- Test Accuracy: 8.12%
- Test Macro F1: 7.11%

This establishes a lower bound for model performance.

**Validation Set Performance**:
- Accuracy: 94.05%
- Macro F1: 93.65%
- Macro Precision: 93.83%
- Macro Recall: 93.51%

**Test Set Performance**:
- Accuracy: 92.87%
- Macro F1: 92.39%
- Macro Precision: 92.36%
- Macro Recall: 92.49%

**Per-Class Test Results** (all 15 intents):

| Intent | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| amendment_history | 0.9643 | 0.9594 | 0.9618 | 197 |
| case_interpretation | 0.9205 | 0.9298 | 0.9251 | 299 |
| compare_provisions | 0.9259 | 0.9375 | 0.9317 | 160 |
| compliance_checklist | 0.9457 | 0.9173 | 0.9313 | 266 |
| cross_act_relation | 0.9636 | 0.9417 | 0.9525 | 309 |
| definitions_lookup | 0.8068 | 0.8554 | 0.8304 | 83 |
| delegated_legislation | 0.8626 | 0.9479 | 0.9032 | 192 |
| exceptions_defences | 0.9650 | 0.9612 | 0.9631 | 258 |
| forms_format_drafting | 0.9462 | 0.9362 | 0.9412 | 94 |
| jurisdiction_applicability | 0.9542 | 0.9703 | 0.9622 | 236 |
| penalties_remedies | 0.9194 | 0.9617 | 0.9401 | 261 |
| procedure | 0.9659 | 0.9497 | 0.9577 | 298 |
| read_provision | 0.8797 | 0.8742 | 0.8770 | 159 |
| research_open | 0.9680 | 0.9030 | 0.9344 | 134 |
| scope_definition | 0.8657 | 0.8286 | 0.8467 | 280 |

**Top Confusion Pairs (Test Set)**:
- scope_definition → case_interpretation: 15 times
- scope_definition → definitions_lookup: 12 times
- case_interpretation → scope_definition: 10 times
- compliance_checklist → delegated_legislation: 9 times
- read_provision → scope_definition: 9 times

**Observations**:
- Strong performance across all intents
- Lowest F1 scores: `definitions_lookup` (0.8304), `scope_definition` (0.8467)
- `scope_definition` shows confusion with multiple related intents

### Confusion Matrix

![Logistic Regression Confusion Matrix](lr_confusion_matrix.png)

The confusion matrix shows excellent performance with most predictions along the diagonal.

### TF-IDF + SVM Comparison

An SVM classifier was also trained for comparison:

**Hyperparameters** (GridSearchCV):
- Best parameters: `C=1.0`, `kernel='linear'`, `gamma='scale'`
- Best CV score: 0.9212

**Test Set Performance**:
- Accuracy: 92.19%
- Macro F1: 91.59%
- Macro Precision: 91.39%
- Macro Recall: 92.02%

The SVM performed slightly worse than Logistic Regression on the test set.

### SVM Confusion Matrix

![SVM Confusion Matrix](svm_confusion_matrix.png)

The SVM confusion matrix shows similar patterns to Logistic Regression but with slightly more errors.

## Model 3: BERT Fine-tuning

### Approach

A transformer-based model using BERT was fine-tuned for intent classification:

1. **Model Selection**: `google-bert/bert-base-uncased` was chosen as the base model.

2. **Tokenization**: 
   - BERT tokenizer with max length 128 tokens
   - Padding to max length
   - Truncation enabled

3. **Input Preparation**: Questions were combined with `act_name` and `section_ref` if available.

4. **Training Configuration**:
   - **Epochs**: 5
   - **Batch size**: 32 (train and eval)
   - **Learning rate**: 2e-5
   - **Optimizer**: AdamW (default)
   - **FP16 training**: Enabled for faster training
   - **Gradient checkpointing**: Enabled to save memory
   - **Evaluation strategy**: Every 50 steps
   - **Save strategy**: Save best model based on eval loss

5. **Hardware**: Training was done on CUDA GPU.

### Pre-training Baseline

Before training, the untrained model was evaluated:
- Validation Accuracy: 4.96%
- Validation Macro F1: 0.63%
- Test Accuracy: 4.96%
- Test Macro F1: 0.63%

This shows the model performs at near-random level before fine-tuning.

### Training Progress

The model was trained for 5 epochs with 2,355 training steps total. Training and evaluation loss curves were plotted to monitor convergence.

![BERT Training Loss Curve](bert_loss_curve.png)

The loss curve shows steady decrease in both training and evaluation loss, indicating successful learning without overfitting.

### Results

**Validation Set Performance**:
- Accuracy: 95.38%
- Macro F1: 95.25%
- Macro Precision: 95.46%
- Macro Recall: 95.06%

**Test Set Performance**:
- Accuracy: 95.29%
- Macro F1: 95.24%
- Macro Precision: 95.19%
- Macro Recall: 95.33%

**Per-Class Test Results** (all 15 intents):

| Intent | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| amendment_history | 0.9697 | 0.9746 | 0.9722 | 197 |
| case_interpretation | 0.9375 | 0.9532 | 0.9453 | 299 |
| compare_provisions | 0.9448 | 0.9625 | 0.9536 | 160 |
| compliance_checklist | 0.9615 | 0.9398 | 0.9506 | 266 |
| cross_act_relation | 0.9617 | 0.9741 | 0.9678 | 309 |
| definitions_lookup | 0.9091 | 0.9639 | 0.9357 | 83 |
| delegated_legislation | 0.9091 | 0.9375 | 0.9231 | 192 |
| exceptions_defences | 0.9880 | 0.9612 | 0.9745 | 258 |
| forms_format_drafting | 0.9892 | 0.9787 | 0.9840 | 94 |
| jurisdiction_applicability | 0.9742 | 0.9619 | 0.9680 | 236 |
| penalties_remedies | 0.9770 | 0.9770 | 0.9770 | 261 |
| procedure | 0.9538 | 0.9698 | 0.9617 | 298 |
| read_provision | 0.9062 | 0.9119 | 0.9091 | 159 |
| research_open | 0.9767 | 0.9403 | 0.9582 | 134 |
| scope_definition | 0.9191 | 0.8929 | 0.9058 | 280 |

**Top Confusion Pairs (Test Set)**:
- scope_definition → case_interpretation: 13 times
- compliance_checklist → delegated_legislation: 9 times
- jurisdiction_applicability → cross_act_relation: 7 times
- scope_definition → definitions_lookup: 7 times
- case_interpretation → scope_definition: 6 times
- read_provision → scope_definition: 6 times

**Per-Intent Error Analysis** (selected examples):

**scope_definition** (lowest F1: 0.9058):
- Correct: 250/280 (89.3%)
- Error rate: 18.6%
- Most confused with: case_interpretation (13 times), definitions_lookup (7 times), read_provision (5 times)

**read_provision** (F1: 0.9091):
- Correct: 145/159 (91.2%)
- Error rate: 18.2%
- Most confused with: scope_definition (6 times)

**compliance_checklist** (F1: 0.9506):
- Correct: 250/266 (94.0%)
- Most confused with: delegated_legislation (9 times)

**Observations**:
- BERT achieved excellent performance on all intents
- Even the lowest-performing intent (scope_definition) achieved 90.58% F1
- The confusion patterns match those identified in EDA vocabulary overlap analysis
- BERT successfully handles the ambiguous and challenging questions

### Confusion Matrix

![BERT Confusion Matrix](bert_confusion_matrix.png)

The confusion matrix shows strong performance with most predictions concentrated on the diagonal.

### Inference Examples

Five test questions were classified by the trained BERT model:

**Question 1**: "What is the punishment under Section 54 of the SEBI Act?"
- Predicted: penalties_remedies (confidence: 97.72%)
- Top 3: penalties_remedies (97.72%), procedure (0.57%), compliance_checklist (0.25%)

**Question 2**: "How has the Motor Vehicles Act changed over time?"
- Predicted: amendment_history (confidence: 98.18%)
- Top 3: amendment_history (98.18%), research_open (0.42%), procedure (0.21%)

**Question 3**: "Where should I file a complaint under the Consumer Protection Act?"
- Predicted: jurisdiction_applicability (confidence: 96.81%)
- Top 3: jurisdiction_applicability (96.81%), procedure (1.28%), cross_act_relation (0.31%)

**Question 4**: "What does 'public servant' mean under the Companies Act?"
- Predicted: scope_definition (confidence: 98.54%)
- Top 3: scope_definition (98.54%), read_provision (0.32%), case_interpretation (0.28%)

**Question 5**: "Compliance checklist for SMEs under the Income Tax Act"
- Predicted: compliance_checklist (confidence: 99.03%)
- Top 3: compliance_checklist (99.03%), research_open (0.14%), penalties_remedies (0.13%)

All predictions are correct with very high confidence, showing the model's strong performance.

## Model Comparison

### Overall Performance Summary

| Model | Validation Accuracy | Validation Macro F1 | Test Accuracy | Test Macro F1 |
|---|---|---|---|---|
| Rule-Based Classifier | 65.93% | 67.92% | 66.18% | 67.59% |
| TF-IDF + Logistic Regression | 94.05% | 93.65% | 92.87% | 92.39% |
| TF-IDF + SVM | 93.55% | 93.06% | 92.19% | 91.59% |
| BERT | 95.38% | 95.25% | 95.29% | 95.24% |

### Visual Comparison

![Model Comparison Chart](model_comparison.png)

The chart clearly shows BERT outperforming all other models, followed closely by TF-IDF with Logistic Regression.

### Key Findings

1. **BERT performs best**: The BERT model achieved the highest accuracy (95.29%) and F1 score (95.24%) on the test set.

2. **TF-IDF models are strong**: Both TF-IDF-based models (Logistic Regression and SVM) achieved over 92% accuracy, showing that traditional ML approaches work well for this task.

3. **Logistic Regression beats SVM**: TF-IDF + Logistic Regression (92.87%) slightly outperformed TF-IDF + SVM (92.19%).

4. **Rule-based is limited**: The rule-based classifier achieved only 66.18% accuracy, demonstrating the difficulty of hand-crafted rules for complex intent classification.

5. **Consistent patterns**: All models struggle most with similar intent pairs identified in EDA:
   - scope_definition ↔ case_interpretation
   - scope_definition ↔ definitions_lookup
   - compliance_checklist ↔ delegated_legislation

6. **BERT handles edge cases better**: BERT's contextual understanding allows it to better handle the ambiguous and challenging questions that were specifically generated in the synthetic data.

7. **Multi-class Logistic Regression works well**: The Logistic Regression successfully handles 15 classes using One-vs-Rest approach, where 15 binary classifiers work together to make predictions.

## Conclusion

This project successfully built and evaluated three different approaches for legal question intent classification. The dataset was expanded to 21,505 samples using synthetic data generation with Gemini models. Comprehensive exploratory data analysis identified key patterns, discriminative keywords, and potential confusion areas.

**Best Model**: BERT (google-bert/bert-base-uncased) fine-tuned for 5 epochs achieved the best performance with **95.29% test accuracy** and **95.24% macro F1 score**. The model handles all 15 intent classes well, with the lowest F1 score being 90.58% for scope_definition.

**Alternative Options**: TF-IDF + Logistic Regression provides a strong alternative with 92.87% test accuracy, requiring less computational resources than BERT while still achieving excellent performance.

**Future Improvements**:
- Address confusion between similar intents (scope_definition, case_interpretation, definitions_lookup)
- Increase samples for underrepresented classes like definitions_lookup (551 samples)
- Experiment with legal-domain BERT models (e.g., legal-bert-base-uncased)
- Implement ensemble methods combining multiple models

The system is ready for deployment in a legal question-answering pipeline where it can route questions to appropriate handling modules based on user intent.