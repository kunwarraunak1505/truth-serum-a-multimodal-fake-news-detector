import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import numpy as np

# Synthetic Data (Replace with your actual data loading)
data = {
    'text': ['This is real news.', 'Fake news alert!', 'Another fake news story.', 'This is legitimate news.', 'Completely fabricated news.'],
    'image_features': [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9], [0.2, 0.1, 0.4], [0.9, 0.8, 0.7]],
    'metadata_features': [[1, 0, 0], [0, 1, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]],
    'label': [1, 0, 0, 1, 0]  # 1: Real, 0: Fake
}
df = pd.DataFrame(data)

# Feature Engineering
vectorizer = TfidfVectorizer()
text_features = vectorizer.fit_transform(df['text']).toarray()

# Combine features
X = np.concatenate((text_features, np.array(df['image_features'].tolist()), np.array(df['metadata_features'].tolist())), axis=1)
y = df['label']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model Training
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Evaluation
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print(f"Accuracy: {accuracy}")
print(f"Classification Report:\n{report}")

#Note: This is a simplified example.  Real-world fake news detection requires significantly more sophisticated feature engineering, model selection, and a much larger, more diverse dataset.  Image feature extraction would typically involve a pre-trained convolutional neural network (CNN).  Metadata features would need to be carefully selected and engineered based on the available data.  Consider using more advanced models like ensemble methods or deep learning architectures for better performance.  Robust error handling and data validation are also crucial in a production environment.