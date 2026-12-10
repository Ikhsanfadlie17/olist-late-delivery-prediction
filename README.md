# Early Warning for Late Deliveries

Can an e-commerce operations team find more late shipments by reviewing the 10% of incoming orders ranked highest for risk? This project uses Olist's public order history to test that question.

## First notebook

[`01-delivery-outcomes.ipynb`](01-delivery-outcomes.ipynb) defines a late delivery, reports how many orders can be evaluated, and plots the late delivery rate by purchase month. An order is late when its actual delivery date falls after its estimated delivery date. The current analysis covers delivered orders with the timestamps needed for that comparison and for monthly grouping.

In the Olist snapshot, 96,470 of 99,441 orders met those criteria. Of the evaluated orders, 6,534 arrived late (6.77%).

Read the saved results on GitHub or [open the notebook in Google Colab](https://colab.research.google.com/github/Ikhsanfadlie17/olist-late-delivery-prediction/blob/main/01-delivery-outcomes.ipynb). To rerun it in Colab, download the ZIP from [Olist on Kaggle](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), upload it as `brazilian-ecommerce.zip` in the Files sidebar, and run the cells in order. To run locally in Jupyter, install pandas and Matplotlib and place the ZIP in `data/brazilian-ecommerce.zip` or the notebook's working directory.

The next experiment will compare a simple business rule and a classification model using later orders as the test period. Both methods will receive the same daily review budget.
