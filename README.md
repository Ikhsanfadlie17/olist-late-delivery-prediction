# Early Warning for Late Deliveries

Can an e-commerce operations team find more late deliveries if it reviews the orders with the highest estimated risk? In the Olist test period, logistic regression found **87 late orders**, compared with **51** for a route-and-freight rule, with the same **1,818 reviews**.

## Results

The June–August 2018 test set contained 18,603 orders with evaluable delivery outcomes, including 672 late deliveries. The simulation allowed reviews of up to 10% of orders each day, rounded down.

| Prioritization method | Orders reviewed | Late orders found | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Route-and-freight rule | 1,818 | 51 | 2.81% | 7.59% |
| Random review (expected) | 1,818 | 65.9 | 3.63% | 9.81% |
| Logistic regression | 1,818 | 87 | 4.79% | 12.95% |

Precision is the share of reviewed orders that arrived late. Recall is the share of all late orders that the review queue found. The random row is an expectation calculated using each day's review budget and observed late rate.

The model found 36 more late orders than the rule and missed 585 overall. It found 87 of 272 late orders with at least one interstate item and **0 of 400** whose items stayed within state lines. Examples are included in [the error analysis](03_route_coverage.ipynb).

## Follow-up on route coverage

The follow-up allocates each day's review slots in proportion to the volume of within-state and interstate orders, then ranks orders by model score within each route group. Both policies use the same scores and budget within each period. Each period uses a model fitted only on orders placed and delivered before the period began.

| 2018 period | Daily review policy | Orders reviewed | Late orders found | Within-state late orders found |
| --- | --- | ---: | ---: | ---: |
| April–May | Global score | 1,329 | 157 | 0 of 160 |
| April–May | Route quota | 1,329 | 131 | 32 of 160 |
| June–August | Global score | 1,818 | 87 | 0 of 400 |
| June–August | Route quota | 1,818 | 133 | 72 of 400 |

Route quotas improved within-state coverage in both periods. Total detections fell by 26 in April–May and rose by 46 in June–August. The share of late orders that were within state also differed between periods (21.4% and 59.5%, respectively). A later time period would help assess the trade-off before selecting a review policy for operations. The June–August results motivated this exploratory follow-up.

## Model improvement with historical features

Seller and route histories use deliveries observed strictly before each order's purchase timestamp. Each model keeps the same route quota and review budget, so the comparison isolates the effect of model inputs and estimator choice.

| 2018 period | Model | Orders reviewed | Late orders found | Within-state late orders found |
| --- | --- | ---: | ---: | ---: |
| April–May | Original logistic regression | 1,329 | 131 | 32 |
| April–May | **Logistic regression with history** | **1,329** | **144** | **30** |
| April–May | Gradient boosting with history | 1,329 | 76 | 18 |
| June–August | Original logistic regression | 1,818 | 133 | 72 |
| June–August | **Logistic regression with history** | **1,818** | **137** | **65** |
| June–August | Gradient boosting with history | 1,818 | 96 | 43 |

The history-based logistic model improved total detections in both periods. It caught two fewer within-state cases in April–May and seven fewer in June–August. The demo model was selected by total detections in April–May, then refitted using outcomes available before June 1. June–August is a previously examined comparison window.

## Daily review demo

[Notebook 05](05_review_queue_demo.ipynb) shows **23 prioritized reviews from 238 orders** on July 16, 2018. Each row shows the order reference, route group, item count, promised days, freight cost, and ranking score. Change `DEMO_DATE` in Colab to replay another day in the June–August cohort.

## Method

- **Outcome.** A delivery is late when its actual delivery date falls after its estimated delivery date. The source contains 99,441 orders. Of the 96,470 evaluated orders, 6,534 arrived late (6.77%).
- **Features.** The model uses one row per order, with item count, seller count, freight cost, an interstate-route flag, promised delivery days, and a weekend flag.
- **Time split.** Training uses orders placed and delivered before June 1, 2018. The test uses orders placed from June 1 onward. Both methods rank the same orders within each day and receive the same review budget.

The evaluation is retrospective and covers delivered orders with the required timestamps. It uses daily batch ranking and measures how many late deliveries could have been flagged for review. The effect of interventions on delivery outcomes would require a separate study.

## Notebooks

| Notebook | What it covers | Run |
| --- | --- | --- |
| [01 · Delivery outcomes](01-delivery-outcomes.ipynb) | Data checks, label definition, and monthly late rates | [Open in Colab](https://colab.research.google.com/github/Ikhsanfadlie17/olist-late-delivery-prediction/blob/main/01-delivery-outcomes.ipynb) |
| [02 · Baseline models](02_features_and_baseline.ipynb) | Business rule, random reference, and original logistic regression | [Open in Colab](https://colab.research.google.com/github/Ikhsanfadlie17/olist-late-delivery-prediction/blob/main/02_features_and_baseline.ipynb) |
| [03 · Error analysis and route quotas](03_route_coverage.ipynb) | Missed orders and coverage under two review policies | [Open in Colab](https://colab.research.google.com/github/Ikhsanfadlie17/olist-late-delivery-prediction/blob/main/03_route_coverage.ipynb) |
| [04 · Historical features](04_historical_features.ipynb) | Point-in-time seller and route signals and model comparison | [Open in Colab](https://colab.research.google.com/github/Ikhsanfadlie17/olist-late-delivery-prediction/blob/main/04_historical_features.ipynb) |
| [05 · Daily review queue demo](05_review_queue_demo.ipynb) | Adjustable replay of a day of prioritized reviews | [Open in Colab](https://colab.research.google.com/github/Ikhsanfadlie17/olist-late-delivery-prediction/blob/main/05_review_queue_demo.ipynb) |

To reproduce the results, download the ZIP from [Olist on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). In Colab, upload it as `brazilian-ecommerce.zip` in the Files sidebar and run the cells in order. Each notebook starts from the ZIP. Stages 02–05 load [shared project code](olist_pipeline.py) from GitHub when it is absent from the working directory. For local Jupyter, start from the repository root, install pandas, NumPy, Matplotlib, and scikit-learn, and put the ZIP in `data/` or the notebook's working directory.
