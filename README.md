# Feedback Topic Classifier

Support teams can use this CLI to suggest a topic for short feedback and flag messages that need a person to review them.

## Skills demonstrated

Python and basic machine learning. The CLI trains a multinomial Naive Bayes classifier with add-one smoothing on a labelled CSV. It sends messages with no known words or tied scores to manual review.

## Setup and examples

Use Python 3.10 or later. The included CSV contains four synthetic examples, with two each for billing and delivery.

```csv
label,message
billing,invoice payment failed
delivery,parcel delivery delayed
```

Run these commands from the project folder.

```sh
python3 classify.py demo.csv "Where is my parcel?"
python3 classify.py demo.csv "Great website!"
python3 -m unittest -v
```

The first two commands print:

```text
delivery
review (no known words)
```

## Limitations

The model uses English letter sequences, ignores word order and negation, and can guess incorrectly when just one familiar word appears. The tests verify behaviour on synthetic examples. Real routing accuracy requires evaluation on representative labelled feedback.

## Resume bullet

Built a dependency-free Python topic classifier with multinomial Naive Bayes and add-one smoothing. Tested both demo topics and manual-review routing for unknown vocabulary and tied scores.
