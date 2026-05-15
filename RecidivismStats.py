import pandas as pd
import scipy.stats as stats

#Load dataset
df = pd.read_csv("3-Year_Recidivism_for_Offenders_Released_from_Prison_in_Iowa_elaborated.csv")

#Clean columns
df.columns = df.columns.str.strip()

#Rename columns
df = df.rename(columns={
    "Race - Ethnicity": "Race_Ethnicity",
    "Recidivism - Return to Prison numeric": "Return to Prison"
})

#Convert age categories to numeric midpoints
df["Age At Release"] = df["Age At Release"].replace({
    "Under 25": 22,
    "25-34": 29.5,
    "35-44": 39.5,
    "45-54": 49.5,
    "55 and Older": 60,
    "under 25": 22,
    "55 and older": 60
})

#Convert numeric columns
df["Age At Release"] = pd.to_numeric(
    df["Age At Release"],
    errors="coerce"
)

df["Return to Prison"] = pd.to_numeric(
    df["Return to Prison"],
    errors="coerce"
)

df["Fiscal Year Released"] = pd.to_numeric(
    df["Fiscal Year Released"],
    errors="coerce"
)

df["Recidivism Reporting Year"] = pd.to_numeric(
    df["Recidivism Reporting Year"],
    errors="coerce"
)

#Descriptive Statistics

numeric_vars = df[
    [
        "Fiscal Year Released",
        "Recidivism Reporting Year",
        "Age At Release",
        "Return to Prison"
    ]
]

mean_std = numeric_vars.agg(
    ["mean", "std"]
).round(2)

print("\nMean and Standard Deviation:")
print(mean_std)

descriptive_stats = numeric_vars.describe().round(2)

print("\nFull Descriptive Statistics:")
print(descriptive_stats)


#Expanded Correlation Table

correlation_table = numeric_vars.corr().round(2)

print("\nCorrelation Table:")
print(correlation_table)


#Chi-Square Test
#Race/Ethnicity vs Return to Prison

contingency_table = pd.crosstab(
    df["Race_Ethnicity"],
    df["Return to Prison"]
)

chi2, p, dof, expected = stats.chi2_contingency(
    contingency_table
)

print("\nChi-Square Test: Race vs Return to Prison")
print("Chi-square:", round(chi2, 3))
print("p-value:", round(p, 4))
print("Degrees of freedom:", dof)

print("\nContingency Table:")
print(contingency_table)


#Additional Chi-Square
#Age Group vs Return to Prison

age_contingency = pd.crosstab(
    df["Age At Release"],
    df["Return to Prison"]
)

chi2_age, p_age, dof_age, expected_age = stats.chi2_contingency(
    age_contingency
)

print("\nChi-Square Test: Age at Release vs Return to Prison")
print("Chi-square:", round(chi2_age, 3))
print("p-value:", round(p_age, 4))
print("Degrees of freedom:", dof_age)


#Return to Prison percentages

return_counts = (
    df["Return to Prison"]
    .value_counts()
    .reset_index()
)

return_counts.columns = [
    "Return to Prison",
    "Count"
]

return_counts["Return to Prison"] = return_counts[
    "Return to Prison"
].replace({
    0: "No",
    1: "Yes"
})

return_counts["Percentage"] = (
    return_counts["Count"]
    / return_counts["Count"].sum()
    * 100
).round(2)

print("\nReturn to Prison Counts and Percentages:")
print(return_counts)