# NewsSense | AG News classification

[Open in Google Colab](https://colab.research.google.com/github/Oumohgh/newssense-text-classification/blob/main/notebook.ipynb) · [View the notebook](notebook.ipynb) · [Explore the dataset](https://huggingface.co/datasets/fancyzhx/ag_news)

NewsSense classifies English news articles into **World**, **Sports**, **Business**, or **Sci/Tech**. It asks a practical question. How much does reading words in sequence help compared with counting distinctive words and phrases?

Consider the headline *Chipmaker shares rise after the launch of a new processor*. The words “shares rise” suggest Business, while “new processor” suggests Sci/Tech. The notebook compares how four classifiers handle articles like this on the same validation split.

## Models

| Classifier | Text representation | What the experiment tests |
| --- | --- | --- |
| Logistic Regression | TF-IDF | How far a linear classifier can get with word and phrase weights |
| Random Forest | Same TF-IDF features | Whether 150 decision trees improve on the linear baseline |
| SimpleRNN | Learned 128-dimensional embeddings | How well a recurrent state summarizes the article |
| LSTM | Learned 128-dimensional embeddings | Whether gated memory improves on SimpleRNN |

TF-IDF uses up to 30,000 unigrams and bigrams. A term must appear in at least two training documents. The neural models use Keras `TextVectorization` with a 20,000-token limit and 200 positions per article. The embedding layer masks zero padding so the recurrent layers can skip it.

## Run locally

Clone the repository and create a virtual environment.

```bash
git clone https://github.com/Oumohgh/newssense-text-classification.git
cd newssense-text-classification
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` on macOS and Linux.

```bash
python -m pip install -r requirements.txt datasets jupyterlab
python -m jupyterlab notebook.ipynb
```

Run the root notebook from top to bottom. The first run downloads AG News from Hugging Face using the `datasets` package. If you use Colab, run `%pip install datasets` in a cell before the imports if the package is missing.

## Read the results

The notebook holds out 15% of the training data for validation, stratified by category with seed 42. It fits TF-IDF and builds the neural vocabulary on the training portion only. The official test split stays separate for final evaluation.

1. Inspect `comparison_df` near the end of the notebook. It ranks the four models by **macro F1**, giving each category equal weight. It also reports accuracy, macro precision and macro recall.
2. Compare the SimpleRNN and LSTM learning curves. A rising validation loss alongside a falling training loss can indicate overfitting.
3. Read the confusion matrices to see which categories account for errors. For example, check how often Business articles are classified as Sci/Tech and how often the reverse happens.

**Evaluation status** — The notebook contains the validation comparison code. Its written conclusions are still open, and final test scores have yet to be reported.

## Repository guide

| Path | Contents |
| --- | --- |
| [notebook.ipynb](notebook.ipynb) | Start here for exploration, preprocessing, training and validation |
| [notebooks/](notebooks/) | Additional notebook copies, including [RNN_LSTM.ipynb](notebooks/RNN_LSTM.ipynb) |
| [requirements.txt](requirements.txt) | Python dependencies, supplemented by the installation command above |
