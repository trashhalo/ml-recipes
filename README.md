# ML Recipes

Standalone repos that each teach one ML technique. Real data, working code, one `uv run` to train.

Every recipe follows the same structure:

```
prepare_data.py    # download + split dataset
train_model.py     # train + evaluate + print results
eval.py            # W&B Weave evaluation dashboard
```

## Recipes

### [food-classifier](https://github.com/trashhalo/food-classifier) — Few-Shot Text Classification

**Technique:** Transfer learning with SetFit. Fine-tune a sentence transformer with just 8 examples per class.

**Lesson:** You don't need thousands of labeled examples. Contrastive learning on a pretrained embedding model gets you 100% accuracy on hotdog vs hamburger with 24 training examples and 3 seconds of training.

**Dataset:** 24 hand-written text examples.

---

### [concrete-strength](https://github.com/trashhalo/concrete-strength) — Hybrid Modeling

**Technique:** PySR discovers a formula from data, then a small transformer learns what the formula can't capture.

**Lesson:** Don't make your neural network learn everything from scratch. Let symbolic regression find the dominant relationship (concrete gets stronger over time: `strength = 10.79 * log(age)`), then train a tiny model on the residuals. Neither model alone is great — together they're 44% better than the transformer alone.

**Dataset:** [UCI Concrete Strength](https://archive.ics.uci.edu/ml/datasets/Concrete+Compressive+Strength) — 1,030 lab measurements.

---

### [wine-codebook](https://github.com/trashhalo/wine-codebook) — Learned Codebooks

**Technique:** Vector quantization learns discrete codes from continuous features. Inspect codes to understand what your model knows, then use the richer hidden layer for prediction.

**Lesson:** Codebooks are x-ray glasses for your model, not the final product. Train a codebook, inspect what each code contains ("code 1 = light, sweet, dense wines"), verify the model learned real structure. Then throw away the codes and use the continuous hidden layer — it's 7% more accurate because it keeps the nuance the discrete codes lose.

**Dataset:** [UCI Wine Quality](https://archive.ics.uci.edu/ml/datasets/Wine+Quality) — 6,497 wine samples.

---

### [house-pricer](https://github.com/trashhalo/house-pricer) — Confidence Filtering

**Technique:** Mixture Density Network predicts a distribution per input, not a point estimate. Filter by confidence to dramatically improve accuracy.

**Lesson:** Your model already knows when it's wrong — you just aren't listening. An MDN gives every prediction a confidence score (sigma). Throw away the bottom 50% by confidence and your remaining predictions are 47% more accurate. You don't need a better model. You need to stop trusting your model when it tells you not to.

**Dataset:** [California Housing](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset) — 20,640 census block groups.

## Where to Start

| If you want to... | Start here |
|---|---|
| Classify text with minimal labeled data | [food-classifier](https://github.com/trashhalo/food-classifier) |
| Combine domain knowledge with neural networks | [concrete-strength](https://github.com/trashhalo/concrete-strength) |
| Understand what your model learned | [wine-codebook](https://github.com/trashhalo/wine-codebook) |
| Know when to trust your model's predictions | [house-pricer](https://github.com/trashhalo/house-pricer) |

## Prerequisites

All recipes use [uv](https://docs.astral.sh/uv/) for dependency management. Install it, then:

```bash
git clone https://github.com/trashhalo/<recipe>
cd <recipe>
uv run prepare_data.py   # if present
uv run train_model.py
```

No GPU required. Everything runs on CPU in minutes.
