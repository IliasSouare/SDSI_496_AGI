import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

#Load data
complete_df = pd.read_csv("3-Year_Recidivism_for_Offenders_Released_from_Prison_in_Iowa_elaborated.csv")
cleaned_df = pd.read_csv("prison_recidivists_with_recidivism_type_only - prison_recidivists_with_recidivism_type_only.csv")

#Clean column names
complete_df.columns = complete_df.columns.str.strip()
cleaned_df.columns = cleaned_df.columns.str.strip().str.replace("_", " ")

#Rename columns
complete_df = complete_df.rename(columns={
    "Race - Ethnicity": "Race_Ethnicity",
    "Recidivism - Return to Prison numeric": "Return to Prison"
})

cleaned_df = cleaned_df.rename(columns={
    "Race - Ethnicity": "Race_Ethnicity",
    "Recidivism - Return to Prison": "Return to Prison",
    "Release Type.1": "Release Type Duplicate"
})

#Convert numeric columns
complete_df["Return to Prison"] = pd.to_numeric(
    complete_df["Return to Prison"],
    errors="coerce"
)

cleaned_df["Days to Recidivism"] = pd.to_numeric(
    cleaned_df["Days to Recidivism"],
    errors="coerce"
)

cleaned_df["Population of Supervising District"] = pd.to_numeric(
    cleaned_df["Population of Supervising District"],
    errors="coerce"
)

#Create outcome label
complete_df["Recidivism Outcome"] = complete_df["Return to Prison"].map({
    1: "Returned to Prison",
    0: "Did Not Return"
})

sns.set_style("whitegrid")

#Race/Ethnicity Distribution

race_counts = complete_df["Race_Ethnicity"].value_counts(normalize=True)

plt.figure(figsize=(10,6))
colors = sns.color_palette("Set2", len(race_counts))

plt.bar(
    race_counts.index,
    race_counts.values,
    color=colors
)

for i, v in enumerate(race_counts.values):
    plt.text(i, v, f"{v*100:.1f}%", ha="center")

plt.title("Distribution of Individuals by Race/Ethnicity")
plt.ylabel("Percentage")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()


#Trend Line Plot by Race

line_data = (
    complete_df.groupby([
        "Recidivism Reporting Year",
        "Race_Ethnicity"
    ])
    .size()
    .reset_index(name="count")
)

plt.figure(figsize=(12,7))

sns.lineplot(
    data=line_data,
    x="Recidivism Reporting Year",
    y="count",
    hue="Race_Ethnicity",
    marker="o",
    palette="Set2"
)

plt.title("Recidivism Trends Over Time by Race/Ethnicity")
plt.xlabel("Year")
plt.ylabel("Count")

plt.legend(
    title="Race/Ethnicity",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.tight_layout()
plt.show()


#Supervising District Distribution

district_counts = complete_df["Main Supervising District"].value_counts(normalize=True)

plt.figure(figsize=(10,8))
colors = sns.color_palette("Blues", len(district_counts))

plt.barh(
    district_counts.index,
    district_counts.values,
    color=colors
)

for i, v in enumerate(district_counts.values):
    plt.text(v, i, f"{v*100:.1f}%", va="center")

plt.title("Distribution by Supervising District")
plt.xlabel("Percentage")
plt.ylabel("Main Supervising District")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()


#Age at Release Distribution (blue)

age_order = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55 and Older"
]

age_counts = (
    complete_df["Age At Release"]
    .value_counts()
    .reindex(age_order)
)

plt.figure(figsize=(10,6))
colors = sns.color_palette("Blues", len(age_counts))

plt.bar(
    age_counts.index,
    age_counts.values,
    color=colors
)

plt.title("Distribution of Age at Release")
plt.xlabel("Age at Release")
plt.ylabel("Count")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()


#Returned to Prison vs Did Not Return

outcome = complete_df["Recidivism Outcome"].value_counts(normalize=True)

plt.figure(figsize=(8,6))
colors = sns.color_palette("Blues", len(outcome))

plt.bar(
    outcome.index,
    outcome.values,
    color=colors
)

for i, v in enumerate(outcome.values):
    plt.text(i, v, f"{v*100:.1f}%", ha="center")

plt.title("Returned to Prison vs. Did Not Return")
plt.xlabel("Recidivism Outcome")
plt.ylabel("Percentage")
plt.tight_layout()
plt.show()


#Same vs Different Offense Type

offense_data = (
    cleaned_df["Is Offense Type Same"]
    .value_counts(normalize=True)
    .reset_index()
)

offense_data.columns = [
    "Is Offense Type Same",
    "Percentage"
]

plt.figure(figsize=(8,6))
colors = sns.color_palette("Blues", len(offense_data))

plt.bar(
    offense_data["Is Offense Type Same"].astype(str),
    offense_data["Percentage"],
    color=colors
)

for i, v in enumerate(offense_data["Percentage"]):
    plt.text(i, v, f"{v*100:.1f}%", ha="center")

plt.title("Same vs. Different Offense Type Among Recidivists")
plt.xlabel("Is Offense Type Same")
plt.ylabel("Percentage")
plt.tight_layout()
plt.show()


#Time to Recidivism (blue)

bins = [0, 100, 200, 300, 400, 500, 1000]
labels = ["0–100", "101–200", "201–300", "301–400", "401–500", "500+"]

cleaned_df["Days Bin"] = pd.cut(
    cleaned_df["Days to Recidivism"],
    bins=bins,
    labels=labels,
    include_lowest=True
)

bin_percent = (
    cleaned_df["Days Bin"]
    .value_counts(normalize=True)
    .sort_index()
)

plt.figure(figsize=(10,6))
colors = sns.color_palette("Blues", len(bin_percent))

plt.bar(
    bin_percent.index.astype(str),
    bin_percent.values,
    color=colors
)

for i, v in enumerate(bin_percent.values):
    plt.text(i, v, f"{v*100:.1f}%", ha="center")

plt.title("Time to Recidivism")
plt.xlabel("Days to Recidivism")
plt.ylabel("Percentage")
plt.tight_layout()
plt.show()


#Stacked Plot

stacked_counts = (
    cleaned_df[
        [
            "Days Bin",
            "Is Offense Type Same"
        ]
    ]
    .dropna()
    .groupby([
        "Days Bin",
        "Is Offense Type Same"
    ])
    .size()
    .reset_index(name="count")
)

stacked_pivot = stacked_counts.pivot(
    index="Days Bin",
    columns="Is Offense Type Same",
    values="count"
).fillna(0)

stacked_percent = stacked_pivot.div(
    stacked_pivot.sum(axis=1),
    axis=0
)

ax = stacked_percent.plot(
    kind="bar",
    stacked=True,
    figsize=(10,6),
    color=sns.color_palette("Blues", len(stacked_percent.columns))
)

for container in ax.containers:
    ax.bar_label(
        container,
        labels=[
            f"{bar.get_height()*100:.1f}%"
            if bar.get_height() > 0 else ""
            for bar in container
        ],
        label_type="center",
        fontsize=9
    )

plt.title("Same vs. Different Offense Type by Time to Recidivism")
plt.xlabel("Days to Recidivism")
plt.ylabel("Percentage")

plt.legend(
    title="Is Offense Type Same",
    bbox_to_anchor=(1.05, 1),
    loc="upper left"
)

plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.show()


#Scatter Plot

district_counts = (
    cleaned_df.groupby("Main Supervising District")
    .size()
    .reset_index(name="Recidivist Count")
)

district_population = (
    cleaned_df[
        [
            "Main Supervising District",
            "Population of Supervising District"
        ]
    ]
    .dropna()
    .drop_duplicates(subset="Main Supervising District")
)

merged_df = pd.merge(
    district_counts,
    district_population,
    on="Main Supervising District"
)

plt.figure(figsize=(10,6))

sns.scatterplot(
    data=merged_df,
    x="Population of Supervising District",
    y="Recidivist Count",
    s=100,
    color="#2171B5"
)

sns.regplot(
    data=merged_df,
    x="Population of Supervising District",
    y="Recidivist Count",
    scatter=False,
    color="black"
)

plt.title("District Population vs Recidivist Count")
plt.xlabel("Population of Supervising District")
plt.ylabel("Number of Recidivists")
plt.tight_layout()
plt.show()