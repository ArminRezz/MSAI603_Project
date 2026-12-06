"""Step 2. The text column of a Native step row, for TF-IDF.

s04_tfidf.py fits the word list on train, then logistic regression.
"""

def step_words(steps):
    # The text column. TF-IDF builds the word list from these strings.
    return steps.text
