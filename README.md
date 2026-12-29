# First machine learning model: who survived the Titanic?

Built while working through the Kaggle Learn **Intro to Machine Learning** course. It follows the course's order: look at the data, pick features, split training from validation rows, fit a model, then measure how wrong it is on rows it has never seen.

**Course:** [Intro to Machine Learning](https://www.kaggle.com/learn/intro-to-machine-learning) on Kaggle Learn, completed 29 December 2026.
**Certificate:** [verify it](https://www.kaggle.com/learn/certification/youssefahmed8908/intro-to-machine-learning) · [image](certificate/certificate.png)

## What it does

- Reads 891 Titanic passengers and turns `Sex` into a 0/1 column
- Fills the 177 missing ages and the missing fares with the median, so no row is thrown away
- Splits the rows 75/25, stratified on survival
- Fits a decision tree, then a 300-tree random forest
- Scores both on the validation rows and prints the confusion matrix
- Prints which features the forest leaned on

## Files

| File | What it is |
| --- | --- |
| `titanic_first_model.py` | The whole program |
| `data/titanic.csv` | The public Titanic training set |
| `run-output.txt` | The output of the run below |
| `requirements.txt` | pandas and scikit-learn |

## Run it

```bash
pip install -r requirements.txt
python3 titanic_first_model.py
```

## Output of the last run

```
rows: 891  survived: 342 (38.4%)
missing values after cleaning: 0
training rows: 668  validation rows: 223

decision tree accuracy:  77.6%
random forest accuracy:  83.4%

random forest confusion matrix on the validation rows
                 predicted dead  predicted survived
  actually dead             121                  16
  actually alive             21                  65

which features the forest leaned on
  Sex      0.331
  Fare     0.256
  Age      0.205
  Pclass   0.119
  SibSp    0.054
  Parch    0.035
```

## Reading the result

83.4% of the 223 validation rows are classified correctly, against 77.6% for a single tree. A single tree overfits a small table like this; averaging 300 trees with `min_samples_leaf=2` pulls that back.

The confusion matrix matters more than the accuracy. The model misses 21 of the 86 survivors, and it never sees the rows it is scoring, so 83.4% is an honest number for this data, not a memorised one.

`Sex` carries the most weight, which matches the plain-Python report in the [titanic analysis repo](https://github.com/YoussefAxiom/kaggle-python): 74.2% of women survived against 18.9% of men.

## Data

The public Titanic training set, 891 rows. No personal data about anyone living.

## Interview question

**Your model scores well on a 25% hold-out. What could still make that number a lie?**

A hold-out is one sample: with 891 rows the validation set is about 223 rows, so a couple of passengers move the score by a point. It can also leak - if any preprocessing saw the validation rows, the score is optimistic. That is why the next repository in this account, kaggle-intermediate-machine-learning, moves to 5-fold cross-validation and adds a leaked feature on purpose to show the score it produces.
