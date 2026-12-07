# Research Note – TiffinRocket Review Classification

## 1. What I compared

I compared Logistic Regression and LinearSVC using the same labelled dataset and TF-IDF features.

**Evaluation method:** Out of 600 labelled reviews, 480 were used for training and 120 for testing. I used an 80:20 stratified split with `random_state=42`.


| Approach | Theme accuracy | Sentiment accuracy | Cost per 1,000 reviews | Notes |
| --- | ---: | ---: | --- | --- |
| Logistic Regression | 86.67% | 82.50% | ₹0 external API/cloud charges | Runs locally |
| LinearSVC | 90.00% | 84.17% | ₹0 external API/cloud charges | Runs locally; selected model |


Both Logistic Regression and LinearSVC run locally using Scikit-learn. They do not require paid AI APIs or cloud services. Therefore, the external API and cloud processing cost is ₹0 per 1,000 reviews when using an existing computer. Electricity and hardware costs were not measured and are excluded from this comparison.


Both trained models used word-level and character-level TF-IDF features.

## 2. Labels

I used the 600 labelled reviews provided in the dataset. The remaining 864 unlabelled reviews were not used for supervised training. I did not manually add labels or perform a systematic audit of the existing labels.

## 3. What I chose and why

I selected LinearSVC because it achieved better theme and sentiment accuracy than Logistic Regression on the same validation split. It runs locally using scikit-learn, requires no external AI API, and is suitable for processing approximately 2,000 reviews per week.

## 4. Where it goes wrong

The model may struggle with sarcasm, informal Hinglish, spelling variations, and reviews containing multiple complaints. Neutral sentiment is particularly difficult to classify. I will inspect actual validation errors to identify specific examples.

## 5. One number that shows it works

**Theme accuracy: 90.00% on 120 held-out reviews.**

**Sentiment accuracy: 84.17% on the same 120 held-out reviews.**

These are validation results and do not guarantee the same accuracy on hidden reviews.
