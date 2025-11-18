# Instagram Data Analysis - Full Project
# ------------------------------------
# Purpose: Load an Instagram dataset saved locally, perform EDA, cleaning,
# text parsing for hashtags, visualizations and save results/plots.
# The script will autodetect the first CSV in configured folders.

# Usage (VS Code terminal):
# 1) create & activate venv
#    python -m venv venv
#    venv\Scripts\Activate.ps1     (PowerShell)
#    venv\Scripts\activate.bat     (CMD)
# 2) install packages
#    pip install pandas numpy matplotlib seaborn openpyxl
# 3) run
#    python instagram_full_project.py

import os
import glob
import re
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# Configuration - paths to check for dataset
# -----------------------------
PREFERRED_DIRS = [r"C:\kaggle\task3", r"C:\kaggle\task 3", r"C:\kaggle\task2", r"C:\kaggle\archive"]
OUTPUT_DIR_NAME = "output_instagram"

# find CSV
csv_file = None
for d in PREFERRED_DIRS:
    if os.path.exists(d):
        files = glob.glob(os.path.join(d, "*.csv"))
        if files:
            csv_file = files[0]
            DATA_DIR = d
            break

if csv_file is None:
    raise FileNotFoundError(f"No CSV found in any of the preferred dirs: {PREFERRED_DIRS}. Put the dataset in one of these folders.")

OUTPUT_DIR = os.path.join(DATA_DIR, OUTPUT_DIR_NAME)
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Using dataset: {csv_file}\nOutput folder: {OUTPUT_DIR}")

# -----------------------------
# 1) Load dataset
# -----------------------------
try:
    df = pd.read_csv(csv_file, encoding='utf-8')
except Exception:
    df = pd.read_csv(csv_file, encoding='latin-1')

print('\nInitial shape:', df.shape)
print('Columns:', df.columns.tolist())

# Save a copy of raw
df.to_csv(os.path.join(OUTPUT_DIR, 'raw_copy.csv'), index=False)

# -----------------------------
# 2) Quick overview
# -----------------------------
print('\nSample rows:')
print(df.head(3))
print('\nMissing values:')
print(df.isnull().sum())

# -----------------------------
# 3) Standardize common columns
# -----------------------------
# Common column name guesses and mapping
col_map = {}
candidates = {
    'likes': ['likes', 'like_count', 'likes_count', 'no_of_likes'],
    'comments': ['comments', 'comment_count', 'comments_count', 'no_of_comments'],
    'caption': ['caption', 'captions', 'text', 'post_text'],
    'timestamp': ['timestamp', 'posted_at', 'post_time', 'date', 'created_time'],
    'username': ['username', 'user', 'user_name', 'owner']
}

for std, opts in candidates.items():
    for o in opts:
        if o in df.columns:
            col_map[o] = std
            break

# rename detected columns
rename_map = {orig: std for orig, std in col_map.items()}
df = df.rename(columns=rename_map)
print('\nAfter renaming columns, available columns:', df.columns.tolist())

# -----------------------------
# 4) Convert numeric columns
# -----------------------------
for col in ['likes', 'comments']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(',', ''), errors='coerce')
        df[col].fillna(0, inplace=True)

# -----------------------------
# 5) Parse timestamps
# -----------------------------
if 'timestamp' in df.columns:
    def try_parse(x):
        if pd.isna(x):
            return pd.NaT
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%d/%m/%Y", "%Y/%m/%d", "%b %d, %Y"):
            try:
                return pd.to_datetime(x, format=fmt)
            except Exception:
                pass
        try:
            return pd.to_datetime(x, errors='coerce')
        except Exception:
            return pd.NaT

    df['timestamp_parsed'] = df['timestamp'].apply(try_parse)
    df['post_date'] = df['timestamp_parsed'].dt.date
    df['post_month'] = df['timestamp_parsed'].dt.to_period('M')
else:
    # if no timestamp, create an index-based pseudo-date
    df['post_date'] = pd.NaT
    df['post_month'] = pd.NaT

# -----------------------------
# 6) Hashtag extraction from caption
# -----------------------------
def extract_hashtags(text):
    if pd.isna(text):
        return []
    return re.findall(r"#\w+", str(text))

if 'caption' in df.columns:
    df['hashtags'] = df['caption'].apply(extract_hashtags)
    # list of all hashtags
    all_hashtags = [ht.lower() for sub in df['hashtags'] for ht in sub]
else:
    df['hashtags'] = [[] for _ in range(len(df))]
    all_hashtags = []

# Save processed data
df.to_csv(os.path.join(OUTPUT_DIR, 'processed_instagram.csv'), index=False)

# -----------------------------
# 7) Visualizations
# -----------------------------
sns.set(style='whitegrid')

# Likes distribution
if 'likes' in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df['likes'].replace(0, np.nan).dropna(), bins=40)
    plt.title('Likes distribution (zero values removed)')
    plt.xlabel('Likes')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'likes_distribution.png'))
    plt.close()

# Comments distribution
if 'comments' in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(df['comments'].replace(0, np.nan).dropna(), bins=40)
    plt.title('Comments distribution (zero values removed)')
    plt.xlabel('Comments')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'comments_distribution.png'))
    plt.close()

# Engagement scatter (likes vs comments)
if 'likes' in df.columns and 'comments' in df.columns:
    plt.figure(figsize=(7,6))
    sns.scatterplot(x='likes', y='comments', data=df.sample(min(2000, len(df))), alpha=0.6)
    plt.title('Likes vs Comments (sample)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'likes_vs_comments.png'))
    plt.close()

# Posts over time
if df['post_month'].notna().any():
    plt.figure(figsize=(10,5))
    monthly = df.groupby('post_month').size()
    monthly.index = monthly.index.to_timestamp()
    monthly.plot()
    plt.title('Number of posts per month')
    plt.ylabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'posts_per_month.png'))
    plt.close()

# Top hashtags
from collections import Counter
ht_counts = Counter([h.lower() for h in all_hashtags])
most_common_ht = ht_counts.most_common(20)
if most_common_ht:
    ht_df = pd.DataFrame(most_common_ht, columns=['hashtag', 'count'])
    plt.figure(figsize=(8,6))
    sns.barplot(x='count', y='hashtag', data=ht_df)
    plt.title('Top 20 Hashtags')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'top_hashtags.png'))
    plt.close()

# Top users by likes
if 'username' in df.columns and 'likes' in df.columns:
    top_users = df.groupby('username')['likes'].sum().sort_values(ascending=False).head(20)
    plt.figure(figsize=(8,6))
    sns.barplot(x=top_users.values, y=top_users.index)
    plt.title('Top 20 users by total likes')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'top_users_by_likes.png'))
    plt.close()

# Save a short report as text
report_lines = []
report_lines.append(f"Dataset used: {os.path.basename(csv_file)}")
report_lines.append(f"Rows: {len(df)}, Columns: {len(df.columns)}")
if 'likes' in df.columns:
    report_lines.append(f"Likes - mean: {df['likes'].mean():.2f}, median: {df['likes'].median():.2f}")
if 'comments' in df.columns:
    report_lines.append(f"Comments - mean: {df['comments'].mean():.2f}, median: {df['comments'].median():.2f}")
report_lines.append(f"Unique hashtags found: {len(ht_counts)}")
if ht_counts:
    report_lines.append(f"Top hashtag: {ht_counts.most_common(1)[0]}")

with open(os.path.join(OUTPUT_DIR, 'quick_report.txt'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))

print('\nSaved processed data, plots and quick report to:', OUTPUT_DIR)
print('Project completed successfully!')
