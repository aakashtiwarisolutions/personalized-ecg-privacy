# Personalized ECG Forecasting: How Fast It Adapts and What It Reveals

A small study on whether a heart model can adapt to a new patient from a few of their heartbeats, and whether the patient code it learns could give away who the patient is.

**Status: work in progress.** Questions 1 and 2 are done. Questions 3 to 6 are next, with full results planned for January 2027.

## Documents

- [Research Plan and First Results (PDF)](docs/Personalized_ECG_Research_Plan.pdf)

## Why I did this

Every heart is a little different, so a model trained on everyone often does poorly for one real person. Recent work on meta-learning ([Meta-iLaD, arXiv:2610.27180](https://arxiv.org/abs/2610.27180)) builds a short code for each environment from a few context samples, without labels, and points out two limits: it needs a few samples from every environment, and it needs enough variety across environments.

I wanted to see what those limits look like on heart data, with each patient as one environment. I also wanted to check something from the privacy side: if the code is very personal, it might work like a fingerprint.

My model is much simpler than Meta-iLaD. It is not a reproduction of that method.

## Questions

1. How many heartbeats from a new patient does the model need before the code helps?
2. Does the benefit grow when the model is trained on more patients?
3. Can codes from two parts of the same recording be matched to the same patient?
4. How much noise has to be added to the code before matching fails, and what does it cost the forecast?
5. Does an ensemble of models become less sure with few beats or an unusual patient?
6. Can someone who only sees the code redraw the patient's heartbeat?

## First results

**Question 1.** Tested on patients the model never saw in training (five-fold cross-validation with whole patients held out, two seeds):

| Context beats | Drop in error vs. one model for everyone | 95% interval | Patients who improved |
|---|---|---|---|
| 1 | 5.0% | -0.7% to 11.0% | 27 of 43 |
| 5 | 6.0% | 0.6% to 12.0% | 27 of 43 |
| 10 | 6.1% | 0.6% to 12.2% | 26 of 43 |
| 50 | 6.1% | 0.5% to 12.2% | 27 of 43 |
| 200 | 6.0% | 0.5% to 12.2% | 27 of 43 |

The gain stops growing after about five beats, and it is very uneven. Some patients improve by more than 40%, while one gets 54% worse.

**A check.** When I gave each patient 50 beats from a different patient instead of their own, the error went up for 38 of 43 patients (median rise 14.3%). So the code is tied to the person.

**Question 2.** Training on more patients helped both models a lot, but the extra gain from the code stayed around 4% to 7% and the intervals overlap. With 43 patients I could not see a clear trend.

![Context size](figures/fig1_context_size.png)

![Training patients](figures/fig2_training_patients.png)

## Setup

- Data: [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/). I dropped the four pacemaker records and joined records 201 and 202 (same person), which leaves 43 patients.
- Lead MLII, baseline drift removed, each beat is 64 points around its R peak.
- Task: forecast the next beat from the last three beats and the times between them.
- Context beats come from the first half of each recording and test beats from the second half.

## How to run it

The data is not included. Download the ZIP from PhysioNet and unzip it first.

~~~
pip install wfdb torch numpy pandas scipy matplotlib
python src/data.py path/to/mit-bih-arrhythmia-database-1.0.0 mitdb_items.npz
python src/run.py mitdb_items.npz q1 results/q1.json 0,1
python src/run.py mitdb_items.npz q2 results/q2.json 0,1
python src/control.py mitdb_items.npz results/control.json 0,1
python src/figures.py results figures
~~~

## Files

| File | What it does |
|---|---|
| `src/data.py` | Reads MIT-BIH, removes baseline drift, cuts beats, builds history and next-beat pairs for each patient |
| `src/model.py` | The one-for-everyone model and the personalized model with the context encoder |
| `src/run.py` | Training and testing on held-out patients for Questions 1 and 2 |
| `src/control.py` | The check that swaps in another patient's beats |
| `src/figures.py` | Makes the figures and `results/summary.json` |

## Progress

- [x] Question 1: context size
- [x] Question 2: number of training patients
- [ ] Question 3: matching codes to patients
- [ ] Question 4: noise on the code
- [ ] Question 5: ensemble uncertainty
- [ ] Question 6: rebuilding beats from the code

## Author

Aakash Tiwari, M.S. Cybersecurity, Rowan University
