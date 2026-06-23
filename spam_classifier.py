import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from scipy.sparse import hstack
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK data
nltk.download('stopwords')

class SpamClassifier:
    def __init__(self):
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))

        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )

        self.models = {
            'naive_bayes': MultinomialNB(),
            'logistic_regression': LogisticRegression(max_iter=1000),
            'random_forest': RandomForestClassifier(
                n_estimators=100,
                random_state=42
            )
        }

        self.best_model = None
        self.best_model_name = None

    def preprocess_text(self, text):
        text = text.lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        text = re.sub(r'\s+', ' ', text).strip()

        words = text.split()

        words = [
            self.stemmer.stem(word)
            for word in words
            if word not in self.stop_words and len(word) > 2
        ]

        return ' '.join(words)

    def load_data(self):
        df = pd.read_csv(
            r"C:\Users\DREAMZ\OneDrive\Desktop\Projects\SMSSpamCollection\SMSSpamCollection",
            sep='\t',
            header=None,
            names=['label', 'message']
        )
        return df

    def prepare_data(self, df):

        df['label_encoded'] = df['label'].map({
            'ham': 0,
            'spam': 1
        })

        df['processed_message'] = df['message'].apply(
            self.preprocess_text
        )

        df['message_length'] = df['message'].apply(len)

        df['word_count'] = df['message'].apply(
            lambda x: len(x.split())
        )

        df['special_char_count'] = df['message'].apply(
            lambda x: sum(
                1 for c in x
                if not c.isalnum() and not c.isspace()
            )
        )

        df['uppercase_count'] = df['message'].apply(
            lambda x: sum(
                1 for c in x if c.isupper()
            )
        )

        return df

    def train(self, df):

        df = self.prepare_data(df)

        X_tfidf = self.vectorizer.fit_transform(
            df['processed_message']
        )

        numerical_features = df[
            [
                'message_length',
                'word_count',
                'special_char_count',
                'uppercase_count'
            ]
        ].values

        X = hstack([X_tfidf, numerical_features])

        y = df['label_encoded']

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        best_accuracy = 0

        print("=" * 50)
        print("MODEL COMPARISON RESULTS")
        print("=" * 50)

        for name, model in self.models.items():

            model.fit(X_train, y_train)

            y_pred = model.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                y_pred
            )

            print(f"\n{name.upper()}")
            print(
                f"Accuracy: {accuracy * 100:.2f}%"
            )

            if accuracy > best_accuracy:
                best_accuracy = accuracy
                self.best_model = model
                self.best_model_name = name

        print(
            f"\nBEST MODEL: {self.best_model_name}"
        )

        y_pred = self.best_model.predict(X_test)

        print("\nClassification Report:\n")
        print(
            classification_report(
                y_test,
                y_pred,
                target_names=[
                    'Ham',
                    'Spam'
                ]
            )
        )

    def predict(self, message):

        processed = self.preprocess_text(
            message
        )

        X_tfidf = self.vectorizer.transform(
            [processed]
        )

        message_length = len(message)

        word_count = len(
            message.split()
        )

        special_char_count = sum(
            1 for c in message
            if not c.isalnum()
            and not c.isspace()
        )

        uppercase_count = sum(
            1 for c in message
            if c.isupper()
        )

        numerical_features = np.array(
            [[
                message_length,
                word_count,
                special_char_count,
                uppercase_count
            ]]
        )

        X = hstack([
            X_tfidf,
            numerical_features
        ])

        prediction = self.best_model.predict(
            X
        )[0]

        probability = self.best_model.predict_proba(
            X
        )[0]

        return {
            "prediction":
                "SPAM"
                if prediction == 1
                else "NOT SPAM",

            "confidence":
                round(
                    max(probability) * 100,
                    2
                )
        }


# ==========================
# RUN PROJECT
# ==========================

classifier = SpamClassifier()

df = classifier.load_data()

classifier.train(df)

print("\n" + "=" * 50)
print("TEST PREDICTIONS")
print("=" * 50)

test_messages = [
    "Hey, are we still meeting for coffee?",
    "WINNER! You've won $5000! Call NOW!",
    "Can you send me the report by tomorrow?",
    "FREE iPhone! Click here to claim your prize!",
    "Meeting rescheduled to 3pm Tuesday"
]

for msg in test_messages:

    result = classifier.predict(msg)

    print("\nMessage:", msg)
    print(
        "Prediction:",
        result["prediction"]
    )
    print(
        "Confidence:",
        result["confidence"],
        "%"
    )

print("\nVectorizer features:",
      len(classifier.vectorizer.get_feature_names_out()))

print("Model expects:",
      classifier.best_model.n_features_in_)