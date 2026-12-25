# Yelp Review Classification

A controlled comparison of four neural architectures on the same text classification
task, built for the Neural Networks course (750039M) at Universidad del Valle.
Individual work, July 2025.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00.svg?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![KerasHub](https://img.shields.io/badge/KerasHub-RoBERTa-D00000.svg?logo=keras&logoColor=white)](https://keras.io/keras_hub/)
[![Report](https://img.shields.io/badge/report-42%20pages-success.svg)](report/informe-final.pdf)

The task is predicting a Yelp review's star rating from its text, framed two ways: as
binary sentiment and as 5-class rating. Four architectures were trained on both, under
three different treatments of class imbalance.

**The full write-up, with every confusion matrix and learning curve, is in
[`report/informe-final.pdf`](report/informe-final.pdf) (Spanish, 42 pages).**

## The page

`web/` is a restaurant kitchen. A review goes in, and each network hangs a ticket with the
way it read the text and the stars it would give.

![Four tickets, one per network, above the review](docs/kitchen.jpg)

- **MLP** averages the words, so its ticket shows them shuffled.
- **RNN** and **LSTM** run in the browser, one word at a time. A word fades as the network
  forgets it. The fading is measured by reading the review again without that word and
  comparing the state of the network.
- **RoBERTa** is too large for the browser. Its answers to the example reviews were recorded.
  The circled words are the ones that change the answer most when hidden, and the lines
  join the pairs with the most attention between them.

The networks on the page are not the ones from the report, whose weights were not kept.
The first three are smaller, and all four were trained with 82,685 Amazon food reviews,
balanced across the five ratings. Yelp does not allow its reviews to be displayed, so the page uses a set marked as public
domain (CC0) instead. Accuracy on 10,335 reviews left out of training:

| | Good or bad | Exact stars |
|---|---|---|
| **MLP** | 81.4% | 47.6% |
| **RNN** | 78.4% | 39.3% |
| **LSTM** | 83.7% | 51.5% |
| **RoBERTa** | 91.0% | 62.8% |

Good means four or five stars, as in the report. These figures and the ones from the report
below come from different reviews and different sizes, so they are not comparable.

```bash
cd web
npm start   # http://localhost:3176, only needs Node
npm test    # compares the browser networks with PyTorch
```

`entrenar/` holds the training code. It needs PyTorch, transformers, pandas and the
[reviews](https://huggingface.co/datasets/jhan21/amazon-food-reviews-dataset).

```bash
cd entrenar
python preparar.py Reviews.csv food.npz
python entrenar.py food.npz out
python roberta.py food.npz roberta-base out/roberta
python grabar.py out/medidas.json out/roberta ejemplos.json ../web/redes/ejemplos.json
```

## The finding worth reading

Class weighting did not work.

Weighting the loss inversely to class frequency is the standard first answer to
imbalanced data. Across every architecture tested here it **failed to remove the bias
toward majority classes, and in some configurations made it worse**. The confusion
matrices show it directly.

What did shift the behaviour was undersampling, and it came at a price: fairness across
classes improved, overall accuracy dropped. That tradeoff only disappeared at scale.
Once the training set grew from ten thousand reviews to millions, the usual penalty for
balancing stopped applying, and the models got both fairer and more accurate.

The negative result is reported rather than buried, because the experiment was set up to
answer the question either way.

## Architectures

Each one was chosen to fix a specific limitation of the one before it.

| | Architecture | What it adds | What broke |
|---|---|---|---|
| 1 | **MLP** | baseline | No notion of word order. Fit the training set almost perfectly and failed to generalize |
| 2 | **SimpleRNN** | temporal memory | Beat the MLP, but unstable learning curves and severe bias on long sequences |
| 3 | **LSTM** | long-range dependencies | More stable and more accurate than the RNN; still overfit on small data |
| 4 | **RoBERTa** | pretrained language knowledge | Best overall. Still confused adjacent star ratings |

RNN and LSTM are built from scratch in Keras: `Embedding` → `SpatialDropout1D` →
recurrent layers → `BatchNormalization` / `LayerNormalization` → dense head. The
transformer is `keras_hub.models.RobertaTextClassifier` from the `roberta_base_en`
preset, fine-tuned at a learning rate of 3e-5.

## Results

Star ratings collapse to two classes cleanly and to five classes badly. That gap is the
main quantitative result.

Test accuracy on the original 10,000-review sample without balancing, and on the larger
balanced sets:

| Architecture | Binary, 10k sample | Binary, large balanced set | 5-class, 10k sample | 5-class, large balanced set |
|---|---|---|---|---|
| **SimpleRNN** | 76.2% | 89.8% (3M reviews) | 34% | 45% (3M reviews) |
| **LSTM** | 81.8% | 90% (3M reviews) | 43% | **61.5%** (3M reviews) |
| **RoBERTa** | 84.3% | **91.7%** (500k reviews) | 52.7% | not run |

Macro F1 on the large balanced binary sets is 0.898 for the RNN, 0.899 for the LSTM and
above 0.91 for RoBERTa.

> **Check the dataset size before quoting a number.** RoBERTa got the best binary result
> with a sixth of the reviews that the RNN and the LSTM were trained on. The best 5-class
> result belongs to the LSTM, and RoBERTa was not trained at that scale on that task. The
> numbers are not comparable across scales and the report keeps them separate.

## Method

**Preprocessing.** Keras `TextVectorization` for standardization and index tokenization,
vocabulary capped at 20,000, spaCy for lemmatization. Sequences truncate at **348
tokens, chosen as the 95th percentile of the length distribution** so that 95% of
reviews survive intact rather than at a round number picked by hand. Split 70/10/20.

**Imbalance.** The 5-class distribution is heavily skewed: 748 one-star reviews against
3,525 four-star. Three treatments were run as a declarative experiment matrix over
`{mode, balance, use_weights}`:

1. **Raw** — original distribution, used as the reference
2. **Balanced** — majority-class undersampling to equal counts
3. **Weighted** — original data, `sklearn` balanced class weights applied in the loss

**Hyperparameters.** Keras Tuner `BayesianOptimization`, 30 trials, maximizing
validation accuracy.

**Scaling.** The full Yelp dump does not fit in a Colab session. It is streamed as
NDJSON in 100,000-line chunks, each written out as a Parquet shard with Polars, then
read back as a single frame. That is what makes the multi-million-row runs possible.

## Layout

```
notebooks/
  01-rnn-lstm-baseline.ipynb    RNN, LSTM and BiLSTM by hand on the 10k sample
  02-rnn-lstm-tuned.ipynb       the same models scaled up, with Bayesian tuning
  03-transformer-roberta.ipynb  RoBERTa fine-tuning through KerasHub
report/
  informe-final.pdf             the full write-up
web/                            the page, with the small networks in web/redes
entrenar/                       training code for the networks of the page
```

The notebooks were written for Colab: they install their own dependencies, pull the
dataset through `kagglehub`, and read and write under a mounted Drive. Paths need
adjusting to run anywhere else.

## Scope

Coursework, not a library. The MLP notebook from the first deliverable was not kept;
that stage survives only in the report, which covers it in full.
