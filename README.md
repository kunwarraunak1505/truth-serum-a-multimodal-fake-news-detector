# Truth Serum: A Multimodal Fake News Detector

**Overview:**

Truth Serum is a machine learning project aimed at developing a robust fake news detection system. Unlike traditional approaches that rely solely on text analysis, Truth Serum leverages a multimodal approach, incorporating textual content, accompanying images, and metadata (e.g., source, publication date) to improve the accuracy and precision of fake news identification. This project seeks to significantly enhance the detection capabilities compared to existing unimodal methods.


**How to Run:**

1. **Clone the repository:** `git clone <repository_url>`
2. **Install dependencies:** `pip install -r requirements.txt`
3. **Run the main script:** `python main.py`

This will run the trained model on a pre-defined dataset and generate the classification results.  You may need to adjust parameters within `main.py`  depending on your specific needs and dataset.  Further details on data input and model parameters can be found in the accompanying documentation (if applicable).


**Example Output:**

The script will output a classification report including precision, recall, F1-score, and support for each class (fake/real).  An example output might look like this:

```
              precision    recall  f1-score   support

       Fake       0.92      0.95      0.93       500
       Real       0.95      0.92      0.93       500

    accuracy                           0.93      1000
   macro avg       0.93      0.93      0.93      1000
weighted avg       0.93      0.93      0.93      1000
```

This indicates the performance of the model on the test dataset.  The specific numbers will vary depending on the model and dataset used.  Further analysis and visualizations of the results may be available within the project's output directory.


**Future Work:**

(Optional: Add planned future improvements or extensions to the project)  For example:  Exploration of different model architectures, incorporation of additional modalities (e.g., video), and development of a user-friendly interface.