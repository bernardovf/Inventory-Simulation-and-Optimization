# Bibitor data

Daily demand, lead times, costs and stock for 3 products at 5 stores of Bibitor, LLC, in 2016.
**Bibitor is a fictional liquor retailer**, written as a teaching case by the
[HUB of Analytics Education](https://www.hubae.org/datvironment/bibitor/). The records are detailed
and consistent, but they are not a real company's.

The files have the same columns as `provided/data/`. To use them, set `DATASET = "bibitor"` in
`forecasting/data.py` or the environment variable `DEMAND_DATASET=bibitor`; results go to
`provided/bibitor/results/`. To run some products only:

```bash
DEMAND_DATASET=bibitor python -m simulation.mip_planner --mode both --parallel --sites S34/B6570 S34/B3405
DEMAND_DATASET=bibitor python -m simulation.stochastic_mip --parallel --sites S34/B6570 S34/B3405
```

`--sites S34` takes all products of store 34. Leave `--sites` out for all 15 store-product pairs.
Each run rewrites the result files with the pairs it solved.

## Stores and products

Stores `S34`, `S38`, `S66`, `S73`, `S76` sell the most units of the 80. The products are the three that
sell the most units in those stores: `B6570` Kendall Jackson Chardonnay, `B3405` Tito's Handmade
Vodka, `B8068` Absolut 80 Proof. `S` is the case's store number and `B` its brand number.

## Training and test period

There is only one year, so the models train on January to June and are tested on July to December
2016 (`SIM_PERIOD` in `forecasting/data.py`). They cannot learn a yearly season from six months:
demand is 23% to 97% higher in the second half, depending on the pair.

## Where each value comes from

| File | Value | Source |
| --- | --- | --- |
| `demand.csv` | units sold per day | sales records. Days without sales are left out, except 31 December |
| `lead_times.csv` | mean and standard deviation | receiving date minus order date of every purchase line in 2016, test period included |
| `initial_inventory.csv` | stock at the end of 30 June 2016 | opening stock on 1 January + receipts - sales |
| `inventory_costs.csv` | `unit_cost` | average purchase price |
| | `stockout_cost_per_unit` | average selling price minus purchase price (the lost margin) |
| | `holding_cost_rate_annual` = 0.25 | **assumption**, as in `provided/data/` |
| | `ordering_cost` = 10 | **assumption**, per order of one product by one store |
| `scenarios_training.csv` | 50 scenarios, July to December | `python -m forecasting.scenarios` |

`is_placeholder` stays `true` for the costs because of the two assumptions. The case has freight per
purchase order, but one order covers many stores and products, so it gives no cost per order here.

For all 15 pairs, opening stock + receipts - sales equals the case's closing stock on 31 December
(the converter stops if it does not).

## Rebuild, or take more stores and products

Download and unzip [this Kaggle copy](https://www.kaggle.com/datasets/harshmadhavan/vendor-performance-analysis)
(about 500 MB, 4 GB unzipped), then:

```bash
python -m forecasting.bibitor --raw path/to/unzipped --stores 5 --products 3
DEMAND_DATASET=bibitor python -m forecasting.scenarios
```

That copy has the whole year, with dates moved from 2016 to 2024; the converter moves them back. A
[more popular copy](https://www.kaggle.com/datasets/bhanupratapbiswas/inventory-analysis-case-study)
keeps the 2016 dates but its sales file is cut at 1,048,575 rows, in February.
