"""
Social Media Reach Analysis
CODTECH Data Science & Analytics Internship Project

Run:
    pip install -r requirements.txt
    python social_media_reach_analysis.py
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "social_media_data.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

df = pd.read_csv(DATA_FILE)
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Basic data cleaning
numeric = ["reach", "impressions", "likes", "comments", "shares", "clicks"]
for col in numeric:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.drop_duplicates(subset=["post_id"])
df[numeric] = df[numeric].fillna(0)
df = df.dropna(subset=["platform", "content_type"])

# Engagement rate: engagements divided by reach
df["engagements"] = df[["likes", "comments", "shares"]].sum(axis=1)
df["engagement_rate_pct"] = (
    df["engagements"] / df["reach"].replace(0, pd.NA) * 100
).fillna(0)

platform_summary = df.groupby("platform", as_index=False).agg(
    total_reach=("reach", "sum"),
    total_impressions=("impressions", "sum"),
    total_engagements=("engagements", "sum"),
    total_clicks=("clicks", "sum"),
    average_engagement_rate=("engagement_rate_pct", "mean"),
)
platform_summary.to_csv(OUT / "platform_summary.csv", index=False)

content_summary = df.groupby("content_type", as_index=False).agg(
    average_reach=("reach", "mean"),
    average_engagement_rate=("engagement_rate_pct", "mean"),
)
content_summary.to_csv(OUT / "content_summary.csv", index=False)

# Visualizations
plt.figure(figsize=(8, 5))
platform_summary.plot(x="platform", y="total_reach", kind="bar", legend=False)
plt.title("Total Reach by Platform")
plt.ylabel("Reach")
plt.tight_layout()
plt.savefig(OUT / "reach_by_platform.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
content_summary.plot(x="content_type", y="average_reach", kind="bar", legend=False)
plt.title("Average Reach by Content Type")
plt.ylabel("Average reach")
plt.tight_layout()
plt.savefig(OUT / "reach_by_content_type.png", dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(df["date"], df["reach"], marker="o")
plt.title("Post Reach Over Time")
plt.xlabel("Date")
plt.ylabel("Reach")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(OUT / "reach_over_time.png", dpi=150)
plt.close()

best_platform = platform_summary.sort_values("total_reach", ascending=False).iloc[0]
best_content = content_summary.sort_values("average_reach", ascending=False).iloc[0]
print("SOCIAL MEDIA REACH ANALYSIS — SUMMARY")
print(f"Posts analyzed: {len(df)}")
print(f"Highest total reach platform: {best_platform['platform']} ({int(best_platform['total_reach'])})")
print(f"Highest average reach content type: {best_content['content_type']} ({best_content['average_reach']:.1f})")
print(f"Outputs saved in: {OUT}")
