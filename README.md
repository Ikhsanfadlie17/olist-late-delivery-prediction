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

The model found 36 more late orders than the rule and missed 585 overall. It found 87 of 272 late orders with at least one interstate item and **0 of 400** whose items stayed within state lines. The evaluation notebook shows the comparison and examples of missed orders.

## Follow-up on route coverage

The follow-up allocates each day's review slots in proportion to the volume of within-state and interstate orders, then ranks orders by model score within each route group. Both policies use the same scores and budget within each period. Each period uses a model fitted only on orders placed and delivered before the period began.

| 2018 period | Daily review policy | Orders reviewed | Late orders found | Within-state late orders found |
| --- | --- | ---: | ---: | ---: |
| April–May | Global score | 1,329 | 157 | 0 of 160 |
| April–May | Route quota | 1,329 | 131 | 32 of 160 |
| June–August | Global score | 1,818 | 87 | 0 of 400 |
| June–August | Route quota | 1,818 | 133 | 72 of 400 |

Route quotas improved within-state coverage in both periods. Total detections fell by 26 in April–May and rose by 46 in June–August. The share of late orders that were within state also differed between periods (21.4% and 59.5%, respectively). A later time period would help assess the trade-off before selecting a review policy for operations. The June–August results motivated this exploratory follow-up.

## Method

- **Outcome.** A delivery is late when its actual delivery date falls after its estimated delivery date. The source contains 99,441 orders. Of the 96,470 evaluated orders, 6,534 arrived late (6.77%).
- **Features.** The model uses one row per order, with item count, seller count, freight cost, an interstate-route flag, promised delivery days, and a weekend flag.
- **Time split.** Training uses orders placed and delivered before June 1, 2018. The test uses orders placed from June 1 onward. Both methods rank the same orders within each day and receive the same review budget.

The evaluation is retrospective and covers delivered orders with the required timestamps. It uses daily batch ranking and measures how many late deliveries could have been flagged for review. The effect of interventions on delivery outcomes would require a separate study.

## Notebooks

| Notebook | What it covers | Run |
| --- | --- | --- |
| [01 · Delivery outcomes](01-delivery-outcomes.ipynb) | Data checks, label definition, and monthly late rates | [Open in Colab](https://colab.research.google.com/github/Ikhsanfadlie17/olist-late-delivery-prediction/blob/main/01-delivery-outcomes.ipynb) |
| [02 · Features and evaluation](02_features_and_baseline.ipynb) | Order-level features, chronological evaluation, missed-case analysis, and the route quota experiment | [Open in Colab](https://colab.research.google.com/github/Ikhsanfadlie17/olist-late-delivery-prediction/blob/main/02_features_and_baseline.ipynb) |

To reproduce the results, download the ZIP from [Olist on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). In Colab, upload it as `brazilian-ecommerce.zip` in the Files sidebar and run the cells in order. For local Jupyter, install pandas, Matplotlib, and scikit-learn and put the ZIP in `data/` or the notebook's working directory.
