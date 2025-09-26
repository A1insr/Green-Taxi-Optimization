# Transportation Demand Modeling – Phase II

**A transportation demand modeling project using OD matrices, gravity models, and optimization techniques for urban travel analysis.**

## Overview
This project focuses on the analysis and modeling of urban travel demand using **Origin-Destination (OD) matrices**, gravity models, and cost functions. The study aims to provide insights into travel patterns, evaluate demand forecasting accuracy, and design an income-maximization framework under realistic traffic and capacity constraints. The data originates from New York City taxi trips (2021), processed and adapted for modeling purposes.

## Methodology
The project was implemented in several stages:

1. **Data Preprocessing**
   - Removal of irrelevant and invalid records (e.g., extreme costs, distances, or durations).
   - Classification of trips based on travel time categories (peak, off-peak, low-traffic).

2. **OD Matrix Construction**
   - Aggregation of trips by pickup and drop-off zones.
   - Adjustment and balancing of the OD matrix, generating a 25×25 analysis grid.

3. **Gravity Model Application**
   - Estimation of demand using exponential and log-normal resistance functions.
   - Model evaluation with **R²** and **RMSE**, selecting the exponential form for higher accuracy (R² = 0.956).

4. **Travel Cost Matrix**
   - Average travel time and distance computed for different time intervals.
   - Use of cost matrices as input for system-level optimization.

5. **Income Model**
   - Allocation of demand across time intervals.
   - Objective function: maximize income based on fixed fare, tips, and distance-based pricing.
   - Constraints: total daily mileage capped at 1000 km, demand fulfillment across regions.

## Results
- **OD Analysis**: Most trips occur within the same region; over 93% of trips are intra-regional.  
- **Gravity Model**: The exponential model outperformed the log-normal model, yielding superior predictive accuracy.  
- **Temporal Demand**: Peak hours (6–9 AM and 6–9 PM) account for the largest share of trips (~58%).  
- **Optimization Outcome**: Revenue is maximized during peak hours, highlighting the importance of demand concentration in high-traffic periods.  

## Key Insights
- OD matrix analysis effectively identifies high-demand areas and travel flows.  
- The gravity model provides reliable demand prediction, supporting urban transportation planning.  
- Focusing on peak-hour trips significantly enhances system profitability.  

## Conclusion and Future Work
The project demonstrates how data-driven modeling can support decision-making in urban transport systems. Future work could include:
- Incorporating multi-modal transportation systems.  
- Extending the income model to dynamic pricing strategies.  
- Applying larger-scale simulations with real-time data integration.  
