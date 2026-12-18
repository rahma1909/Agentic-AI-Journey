# %% [markdown]
# ## Objective
# Build an end-to-end NLP pipeline to preprocess raw English text using regex and standard NLP techniques,
# then apply machine learning for sentiment classification.

# %% [markdown]
# # Install required libraries and Imports
# 
# 
# 

# %%
!pip install nltk kagglehub

# %%
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import string
import unicodedata
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# %%
import kagglehub

# %% [markdown]
# # Download & Load Dataset

# %%
path = kagglehub.dataset_download("abdelmalekeladjelet/sentiment-analysis-dataset")

print("Path to dataset files:", path)

# %%
!mkdir Data
!cp -r /kaggle/input/sentiment-analysis-dataset /content/Data

# %%
English_df = pd.read_csv('/content/Data/sentiment-analysis-dataset/sentiment_data.csv',index_col=0)
English_df.head()

# %% [markdown]
# # NLTK Resources

# %%
nltk.download('punkt', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('omw-1.4', quiet=True)

# %% [markdown]
# #English Preprocessing
# Text Normalization (Lowercase + Regex Cleaning)

# %%
English_df['Comment'] = English_df['Comment'].str.lower()

# %%
English_df

# %%
clean_text = English_df['Comment'].astype(str).apply(
    lambda x: re.sub(r"[’'‘]", " ", x)
)

clean_text

# %%
for i in range(5):
    print("ORIGINAL :", English_df['Comment'].iloc[i])
    print("CLEANED  :", clean_text.iloc[i])
    print("-" * 50)

# %%
English_df['Comment'].str.contains(r'[^\w\s]').sum()


# %%
clean_text.str.contains(r'[^\w\s]').sum()


# %%
clean_text.str.contains(r'[A-Z]').sum()


# %%
import regex

clean_text = English_df['Comment'].astype(str).apply(
    lambda x: regex.sub(r"\p{P}+", " ", x)
)


# %%
clean_text = English_df['Comment'].astype(str).apply(lambda x: re.sub(r'\w*\d\w*', ' ', x))

# %%
import pandas as pd

num_with_numbers = clean_text.astype(str).str.contains(r'\d').sum()
print(f"Number of comments containing digits: {num_with_numbers}")


# %%
all_words = set(cv.get_feature_names_out())
print("Number of features after stopword removal:", len(all_words))


# %%
stop_words = set(stopwords.words('english'))

# Function to check which stopwords exist in a text
def check_stopwords(text):
    words = text.split()
    return [word for word in words if word in stop_words]

# Apply to dataframe
English_df['stopwords_found'] = clean_text.apply(check_stopwords)

# Check rows that still contain stopwords
rows_with_stopwords = English_df[English_df['stopwords_found'].str.len() > 0]

print(f"Number of comments with stopwords: {len(rows_with_stopwords)}")
rows_with_stopwords[['Comment', 'stopwords_found']].head(10)


# %% [markdown]
# # Tokenization & Lemmatization

# %%
def tokenize_text(text):
    text = str(text)
    # Split by non-word characters, keep only letters
    tokens = re.findall(r'\b\w+\b', text.lower())
    return tokens

# Apply tokenization
English_df['tokens'] = English_df['Comment'].apply(tokenize_text)


# %%
print(English_df[['Comment', 'tokens']].head())

# %%
lemmatizer = WordNetLemmatizer()
def preprocess_text(text):
    text = str(text).lower()
    tokens = re.findall(r"\b\w+(?:'\w+)?\b", text)
    # Lemmatization
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return lemmatized_tokens

English_df['tokens'] = English_df['Comment'].apply(preprocess_text)

# %%
English_df['processed_text'] = English_df['tokens'].apply(lambda x: ' '.join(x))

# %%
print(English_df[['Comment', 'tokens', 'processed_text']].head())


# %% [markdown]
# # Vectorization

# %%
X = English_df['processed_text']
y = English_df['Sentiment']

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# %%
cv = CountVectorizer(stop_words='english', ngram_range=(1,1))
X_train_cv = cv.fit_transform(X_train)
X_test_cv = cv.transform(X_test)

print("Number of features:", len(cv.get_feature_names_out()))

# %% [markdown]
# # Classification & Evaluation

# %%
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train_cv, y_train)

# %%
y_pred = clf.predict(X_test_cv)

# %%
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# %% [markdown]
# ## Conclusion
# This notebook demonstrates a complete NLP preprocessing and sentiment analysis pipeline,
# starting from raw text cleaning to feature extraction and machine learning classification.
# 

