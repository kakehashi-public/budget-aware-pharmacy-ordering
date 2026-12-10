"""Multi-drug pharmacy ordering under a shared daily budget.

Code for "When Does Budget-Aware Training Help? Multi-Drug Pharmacy Ordering
under Shared Budget Constraints" (AAAI-27). Modules follow the paper:

The method (Sec. 4)

- ``prior``       Scheduled Refill prior.
- ``model``       Transformer residual on top of the prior.
- ``budget``      Budget-adjusted quantile, reorder points and Lagrangian bisection.
- ``objectives``  Training objectives: PtO, Cost-Aware, Budget-Aware (Eq. 15).
- ``training``    Training loop and model selection.

Evaluation (Sec. 5)

- ``baselines``   Heuristic and Prior baselines.
- ``simulation``  Rolling simulation and metrics.

Data and running

- ``data``        Panel checks and per-timestep tensors.
- ``pipeline``    Raw records to the daily panel, the budget, and one method's run.
- ``synthetic``   Synthetic pharmacy generator.
"""

__version__ = "0.1.0"
