import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score
from pulp import LpMaximize, LpProblem, LpVariable, lpSum


# Load the dataset
data = pd.read_csv("2021_Green_Taxi_Trip_Data.csv", low_memory=False)

columns_to_delete = ['RatecodeID',
                     'store_and_fwd_flag',
                     'improvement_surcharge',
                     'ehail_fee',
                     'mta_tax',
                     'extra',
                     'congestion_surcharge',
                     ]

# Drop the specified columns
data = data.drop(columns=columns_to_delete)

data['lpep_pickup_datetime'] = pd.to_datetime(data['lpep_pickup_datetime'], format='%m/%d/%Y %I:%M:%S %p')
data['lpep_dropoff_datetime'] = pd.to_datetime(data['lpep_dropoff_datetime'], format='%m/%d/%Y %I:%M:%S %p')

data['trip_duration'] = (data['lpep_dropoff_datetime'] - data['lpep_pickup_datetime']).dt.total_seconds() / 60

# Filter data
data = data[data['trip_distance'] > 0]
data = data[data['total_amount'] > 0]
data = data[data['passenger_count'] > 0]
data = data[data['trip_duration'] > 0]

# Step1: Group by PULocationID and DOLocationID, then count trips & balancing

od_matrix = data.groupby(['PULocationID', 'DOLocationID']).size().reset_index(name='trip_count')
od_matrix_pivot = od_matrix.pivot(index='PULocationID', columns='DOLocationID',
                                  values='trip_count').fillna(0)

target_total_trips = od_matrix_pivot.values.sum()

# Current matrix
data = data.dropna(subset=['VendorID'])

od_matrix = data.groupby(['PULocationID', 'DOLocationID']).size().reset_index(name='trip_count')
od_matrix_pivot = od_matrix.pivot(index='PULocationID', columns='DOLocationID',
                                  values='trip_count').fillna(0)

current_total_trips = od_matrix_pivot.values.sum()

balancing_ratio = target_total_trips / current_total_trips

# Balance the matrix
od_matrix_pivot = od_matrix_pivot * balancing_ratio


# Save the OD matrix
od_matrix_pivot.to_csv("od_matrix.csv")


# Find the pair with the maximum trips
most_trips = od_matrix.loc[od_matrix['trip_count'].idxmax()]

print("The two parts of the city with the most trips between them are:")
print(f"Pickup Location ID: {most_trips['PULocationID']}, Drop-off Location ID: {most_trips['DOLocationID']}")
print(f"Number of Trips: {most_trips['trip_count']}")


# Calculate total trips for each section
total_trips_per_section = od_matrix.groupby('PULocationID')['trip_count'].sum().reset_index(name='total_trips')

# Filter trips where origin and destination are the same
within_section_trips = od_matrix[od_matrix['PULocationID'] == od_matrix['DOLocationID']]
within_section_trips = within_section_trips.drop(['DOLocationID'], axis=1).rename(columns={'trip_count': 'within_section_trips'})

# Merge the two DataFrames
merged_data = pd.merge(total_trips_per_section, within_section_trips, on='PULocationID', how='left')
merged_data['within_section_trips'] = merged_data['within_section_trips'].fillna(0)

# Calculate the percentage of trips within the same section
merged_data['percentage_within'] = (merged_data['within_section_trips'] / merged_data['total_trips']) * 100

# Sort by percentage in descending order
sorted_data = merged_data.sort_values(by='percentage_within', ascending=False).reset_index()

# Display the result
print("City sections ranked by percentage of trips occurring within the same section:")
print(sorted_data[['PULocationID', 'percentage_within']])


# Step 2: Extract the 25x25 submatrix with the highest weight
def extract_submatrix(matrix, size):
    total_weights = matrix.sum(axis=1) + matrix.sum(axis=0)
    top_indices = total_weights.nlargest(size).index
    submatrix = matrix.loc[top_indices, top_indices]
    return submatrix


sub_od_matrix = extract_submatrix(od_matrix_pivot, 25)
sub_od_matrix = sub_od_matrix.loc[sub_od_matrix.index.sort_values()].sort_index(axis=1)


# Step 3: Add a dummy region for balancing
def add_dummy_region(matrix):
    total_supply = matrix.sum(axis=1)
    total_demand = matrix.sum(axis=0)
    supply_diff = total_demand.sum() - total_supply.sum()
    if supply_diff > 0:
        matrix['Dummy'] = supply_diff
        matrix.loc['Dummy'] = [0] * (len(matrix.columns) - 1) + [supply_diff]
    return matrix


balanced_matrix = add_dummy_region(sub_od_matrix)


# Step 4: Predict demand using the Gravity Model
def GravityDistributionModel(od_matrix, cost_matrix, alpha, beta, error, resistance_function):
    """
    Predict the distribution of trips based on the gravity model.
    Parameters:
        od_matrix (numpy.ndarray): Initial OD matrix (2D array).
        cost_matrix (numpy.ndarray): 2D array of input values for c_ij.
        alpha (float): The parameter alpha.
        beta (float): The parameter beta.
        error (float): Error% threshold.
        resistance_function (str): The type of resistance function ('exponential' or 'lognormal').

    Returns:
        numpy.ndarray: Predicted OD matrix.
        float: Final error percentage.
    """
    # Ensure od_matrix is float to allow adjustments
    od_matrix = od_matrix.astype(float)

    # Validate input matrix dimensions
    if od_matrix.shape[0] != 2:
        raise ValueError("OD matrix must have two rows (origins and destinations).")
    if od_matrix.shape[1] != cost_matrix.shape[0]:
        raise ValueError("Cost matrix and OD matrix dimensions are inconsistent.")

    # Balancing OD matrix
    origin_totals = np.sum(od_matrix, axis=1)  # Row sums
    O = origin_totals[0]  # Total trips generated
    D = origin_totals[1]  # Total trips attracted
    delta = O - D
    if delta > 0:
        od_matrix[1] += delta / len(od_matrix[1])  # Adjust destinations
    elif delta < 0:
        od_matrix[0] += -delta / len(od_matrix[0])  # Adjust origins

    # Adjusting Cost Matrix based on resistance function
    if resistance_function == "exponential":
        cost_matrix = alpha * np.exp(-beta * cost_matrix)
    elif resistance_function == "lognormal":
        sigma = 1  # Assuming standard deviation (adjust if needed)
        mu = np.mean(np.log(cost_matrix + 1))  # Avoid log(0)
        cost_matrix = alpha / (sigma * np.sqrt(2 * np.pi)) * np.exp(-((np.log(cost_matrix + 1)
                                                                       - mu) ** 2) / (2 * sigma ** 2))
    else:
        raise ValueError("Invalid resistance function. Choose 'exponential' or 'lognormal'.")

    T = np.zeros_like(cost_matrix)  # Initialize predicted OD matrix
    num_zones = od_matrix.shape[1]
    B = np.ones(num_zones)  # Destination balancing factors
    A = np.ones(num_zones)  # Origin balancing factors

    # Iterative proportional fitting
    E = 100  # Initialize error percentage
    while E > error:
        # Update origin balancing factors (A)
        for i in range(num_zones):
            Sum = sum(B[j] * od_matrix[1][j] * cost_matrix[i][j] for j in range(num_zones))
            A[i] = 1 / Sum if Sum != 0 else 0

        # Update destination balancing factors (B)
        for j in range(num_zones):
            Sum = sum(A[i] * od_matrix[0][i] * cost_matrix[i][j] for i in range(num_zones))
            B[j] = 1 / Sum if Sum != 0 else 0

        # Update T matrix (predicted OD matrix)
        for i in range(num_zones):
            for j in range(num_zones):
                T[i][j] = A[i] * od_matrix[0][i] * B[j] * od_matrix[1][j] * cost_matrix[i][j]

        # Calculate error
        row_diff = np.abs(od_matrix[0] - np.sum(T, axis=1))  # Row sum differences
        col_diff = np.abs(od_matrix[1] - np.sum(T, axis=0))  # Column sum differences
        E = ((np.sum(row_diff) + np.sum(col_diff)) / max(np.sum(od_matrix, axis=1))) * 100

    return T, E


# Predict demand for next year
alpha = 1
beta = 0.1
error = 0.03

# Predicted Oi & Di matrix
# Add a sum for each column
balanced_matrix['Column_Sum'] = balanced_matrix.sum(axis=0)

# Add a sum for each row
balanced_matrix.loc['Row_Sum'] = balanced_matrix.sum(axis=1)

# The predicted matrix
predicted_matrix = np.array([balanced_matrix['Column_Sum'][:-1], balanced_matrix.loc['Row_Sum'][:-1]])


# Cost matrix
# Getting zones
# Extract the zone indices from balanced_matrix
zones = balanced_matrix.index[:-1]  # Exclude the dummy row
zone_labels = list(zones)  # Get the labels (PULocationIDs)

# Create a cost matrix by adjusting row and column names
cost_matrix = pd.DataFrame(0, index=zones, columns=zones)
cost_matrix.rename_axis('PULocationID', axis='index', inplace=True)
cost_matrix.rename_axis('DOLocationID', axis='columns', inplace=True)

# Calculate the average cost for each pair of zones.
for pu in zones:
    for do in zones:
        filtered_rows = data[(data['PULocationID'] == pu) & (data['DOLocationID'] == do)]

        # Calculating average cost
        if not filtered_rows.empty:
            cost_matrix.loc[pu, do] = filtered_rows['total_amount'].mean()
        else:
            cost_matrix.loc[pu, do] = 1000 # If there is no data, we consider the cost to be  a large amount (1000).

demand_exponential = GravityDistributionModel(predicted_matrix,
                                              np.array(cost_matrix), alpha, beta, error, 'exponential')[0]
demand_lognormal = GravityDistributionModel(predicted_matrix,
                                            np.array(cost_matrix), alpha, beta, error, 'lognormal')[0]

# Convert numpy arrays to DataFrames
demand_exponential = pd.DataFrame(
    demand_exponential,
    index=zone_labels,
    columns=zone_labels
)

demand_lognormal = pd.DataFrame(
    demand_lognormal,
    index=zone_labels,
    columns=zone_labels
)


# Step 5: Compare the predicted matrices (RMSE and R^2)
def compare_matrices(actual, predicted):
    rmse = np.sqrt(((actual - predicted) ** 2).mean().mean())
    r_squared = 1 - ((actual - predicted) ** 2).sum().sum() / ((actual - actual.mean()) ** 2).sum().sum()
    return rmse, r_squared


rmse_exp, r2_exp = compare_matrices(balanced_matrix, demand_exponential)
rmse_log, r2_log = compare_matrices(balanced_matrix, demand_lognormal)

print('MSE & R2 for exponential is: ')
print(rmse_exp)
print(r2_exp)

print('\nMSE & R2 for lognormal is: ')
print(rmse_log)
print(r2_log)


if rmse_exp < rmse_log:
    selected_demand = demand_exponential
else:
    selected_demand = demand_lognormal


print('Demand matrix:')
print(selected_demand)

# Step 6: Enhance the model with cost, distance, and tips
# Cost matrix (average price per trip for each time group)

# Specify time groups

# Extract hour from pickup datetime
data['hour'] = data['lpep_pickup_datetime'].dt.hour


# Define a function to classify time periods (Based on phase I)
def classify_time(hour):
    if 9 <= hour < 18:
        return 'High Traffic'
    elif 1 <= hour < 5:
        return 'Low Traffic'
    else:
        return 'Normal Traffic'


# Apply the function to classify each trip
data['traffic_period'] = data['hour'].apply(classify_time)

# Drop the hour column if not needed
data.drop(columns=['hour'], inplace=True)

# Calculate the count of trips in each traffic period
traffic_counts = data['traffic_period'].value_counts()

# Calculate the percentage of trips for each period
traffic_percentage = (traffic_counts / len(data)) * 100

# Display the results as a DataFrame
traffic_summary = pd.DataFrame({
    'Traffic Period': traffic_counts.index,
    'Count': traffic_counts.values,
    'Percentage': traffic_percentage.values
})

# Sort the summary by traffic period if needed
traffic_summary.sort_values(by='Traffic Period', inplace=True)

print('Trips for each time period:')
print(traffic_summary)

high_traffic_demand_matrix = 0.58 * selected_demand
normal_traffic_demand_matrix = 0.39 * selected_demand
low_traffic_demand_matrix = 0.03 * selected_demand

high_traffic_demand_matrix.to_csv("high_traffic_demand_matrix.csv")
normal_traffic_demand_matrix.to_csv("normal_traffic_demand_matrix.csv")
low_traffic_demand_matrix.to_csv("low_traffic_demand_matrix.csv")


print('Demand Matrix for High Traffic:')
print(high_traffic_demand_matrix)
print('\nDemand Matrix for NormL Traffic:')
print(normal_traffic_demand_matrix)
print('\nDemand Matrix for Low Traffic:')
print(low_traffic_demand_matrix)

# Initialize dictionaries to store cost matrices for each time period
cost_matrices = {}

# Define traffic periods
time_periods = ['High Traffic', 'Normal Traffic', 'Low Traffic']

# Loop through each time period and calculate the cost matrix
for period in time_periods:
    # Filter data for the specific time period
    period_data = data[data['traffic_period'] == period]

    # Initialize an empty cost matrix for this period
    cost_matrix_period = pd.DataFrame(0, index=zones, columns=zones)
    cost_matrix_period.rename_axis('PULocationID', axis='index', inplace=True)
    cost_matrix_period.rename_axis('DOLocationID', axis='columns', inplace=True)

    # Calculate the average cost for each pair of zones
    for pu in zones:
        for do in zones:
            filtered_rows = period_data[(period_data['PULocationID'] == pu) & (period_data['DOLocationID'] == do)]

            # Calculate the average cost
            if not filtered_rows.empty:
                cost_matrix_period.loc[pu, do] = filtered_rows['total_amount'].mean()
            else:
                cost_matrix_period.loc[pu, do] = 1000  # Assign a high cost if no data is available for this pair

    # Save the cost matrix for this time period
    cost_matrices[period] = cost_matrix_period
    cost_matrix_period.to_csv(f"{period.lower().replace(' ', '_')}_cost_matrix.csv")

# Print the cost matrices for each time period
for period, matrix in cost_matrices.items():
    print(f"\nCost Matrix for {period}:")
    print(matrix)

# Distance matrix (average distance between areas)
distance_matrix = pd.DataFrame(0, index=zones, columns=zones)
distance_matrix.rename_axis('PULocationID', axis='index', inplace=True)
distance_matrix.rename_axis('DOLocationID', axis='columns', inplace=True)

# Calculate the average distance for each pair of zones.
for pu in zones:
    for do in zones:
        filtered_rows = data[(data['PULocationID'] == pu) & (data['DOLocationID'] == do)]

        # Calculating average distance
        if not filtered_rows.empty:
            distance_matrix.loc[pu, do] = filtered_rows['trip_distance'].mean()
        else:
            distance_matrix.loc[pu, do] = 1000  # If there is no data, we consider the cost to be  a large amount (1000).

distance_matrix.to_csv("distance_matrix.csv")

print('Distance matrix:')
print(distance_matrix)


# Tip matrix
data = pd.get_dummies(data, columns=['traffic_period'], drop_first=True)

data["year"] = data["lpep_pickup_datetime"].dt.year
data["month"] = data["lpep_pickup_datetime"].dt.month
data["day"] = data["lpep_pickup_datetime"].dt.day

# Drop the original date column
data = data.drop(columns=["lpep_pickup_datetime"])
data = data.drop(columns=["lpep_dropoff_datetime"])

data["tipped"] = data["tip_amount"] > 0
data["tipped"] = data["tipped"].astype("int")

feature_names = data.drop(columns=["tipped", "tip_amount"]).columns
target_name = "tipped"

X_train, X_test, y_train, y_test = train_test_split(data[feature_names], data[target_name], test_size=0.3, random_state=42)

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

rf_model.fit(X_train, y_train)

y_pred = rf_model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

# Predicting tip for each zone pair
tip_matrix = pd.DataFrame(0, index=zones, columns=zones)
tip_matrix.rename_axis('PULocationID', axis='index', inplace=True)
tip_matrix.rename_axis('DOLocationID', axis='columns', inplace=True)

# Iterate through each zone pair and make predictions
for pu in zones:
    for do in zones:
        # Filter rows for the current zone pair
        filtered_data = data[(data['PULocationID'] == pu) & (data['DOLocationID'] == do)]

        # If there are no records for this pair, skip
        if filtered_data.empty:
            continue

        # Make predictions for each trip in this pair
        X_filtered = filtered_data[feature_names]  # Use the same features as in training
        tip_pred = rf_model.predict(X_filtered)

        # Calculate the percentage of trips with a tip (average of predictions)
        tip_percentage = np.mean(tip_pred)  # This is the proportion of trips with tips for this pair

        # Fill in the tip matrix with the predicted tip probability
        tip_matrix.loc[pu, do] = tip_percentage

# Change target to 'tip_amount' for regression
target_name = "tip_amount"  # Adjust target to tip_amount for regression

# Train the model
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)

# For each zone pair, predict the average tip amount
tip_amount_matrix = pd.DataFrame(0, index=zones, columns=zones)
tip_amount_matrix.rename_axis('PULocationID', axis='index', inplace=True)
tip_amount_matrix.rename_axis('DOLocationID', axis='columns', inplace=True)

# Iterate through each zone pair and make predictions
for pu in zones:
    for do in zones:
        filtered_data = data[(data['PULocationID'] == pu) & (data['DOLocationID'] == do)]

        if filtered_data.empty:
            continue

        # Predict the tip amount for each trip
        X_filtered = filtered_data[feature_names]
        tip_amount_pred = rf_model.predict(X_filtered)

        # Fill in the tip amount matrix with the average predicted tip
        tip_amount_matrix.loc[pu, do] = np.mean(tip_amount_pred)


tip_matrix.to_csv("tip_probability_matrix.csv")
tip_amount_matrix.to_csv("tip_amount_matrix.csv")

print('tip matrix:')
print(tip_matrix)


# Optimization
locations = selected_demand.index.tolist()
times = ['high', 'normal', 'low']

# Create optimization model
model = LpProblem("Maximize_Revenue", LpMaximize)

# Define decision variables for trips between locations at different times
x = LpVariable.dicts("X", [(i, j, t) for i in locations for j in locations for t in times],
                     lowBound=0, cat="Continuous")

# Define the objective function
objective = lpSum(
    40 * x[i, j, t] for i in locations for j in locations if i != j for t in times
) + lpSum(
    5 * accuracy * x[i, j, t] for i in locations for j in locations if i != j for t in times
)

# Add the objective function to the model
model += objective

# Add total distance constraint
model += lpSum(
    distance_matrix.loc[i, j] * x[i, j, t]
    for i in locations for j in locations if i != j for t in times
) <= 1000, "Total_Distance"

# Add demand constraints for each location pair and time
for i in locations:
    for j in locations:
        if i != j:
            for t in times:
                model += x[i, j, t] <= selected_demand.loc[i, j], f"Demand_Constraint_{i}_{j}_{t}"

# Solve the model
model.solve()

# Output results
print("Status:", model.status)
print("Objective Value (Profit):", model.objective.value())

# Collect decision variable values into a DataFrame
decision_values = pd.DataFrame([
    {"PULocationID": i, "DOLocationID": j, "Time": t, "Trips": x[i, j, t].varValue}
    for i in locations for j in locations if i != j for t in times
])

# Save the decision values to a CSV file
decision_values.to_csv('Optimal_Decisions.csv', index=False)