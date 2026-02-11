import os
import pandas as pd
import numpy as np

def analyze_category_lengths(root_dir="./training_data"):
    data_list = []
    
    if not os.path.exists(root_dir):
        print(f"ディレクトリ {root_dir} が見つかりません。")
        return

    print("🔍 カテゴリー別にデータをスキャン中...")
    
    # データの収集
    for root, dirs, files in os.walk(root_dir):
        if "combined_input.csv" in files:
            file_path = os.path.join(root, "combined_input.csv")
            
            # パスからカテゴリー名を抽出 (./training_data/category/folder/...)
            parts = os.path.normpath(file_path).split(os.sep)
            # root_dir直後のフォルダ名をカテゴリーとみなす
            try:
                root_idx = parts.index(os.path.basename(root_dir.strip("./")))
                category = parts[root_idx + 1]
            except:
                category = "Unknown"

            try:
                # 行数（フレーム数）のみを高速に取得
                df = pd.read_csv(file_path, usecols=[0])
                frame_count = len(df)
                data_list.append({
                    "Category": category,
                    "Path": file_path,
                    "Frames": frame_count
                })
            except Exception as e:
                print(f"❌ エラー: {file_path} - {e}")

    if not data_list:
        print("データが見つかりませんでした。")
        return

    df_all = pd.DataFrame(data_list)

    # --- カテゴリー別の統計量計算 ---
    stats = df_all.groupby("Category")["Frames"].agg(['count', 'mean', 'std', 'min', 'max']).reset_index()
    stats.columns = ['Category', 'File Count', 'Mean', 'Std Dev', 'Min', 'Max']

    print("\n📊 カテゴリー別統計一覧")
    print("-" * 85)
    print(f"{'Category':<20} | {'Count':<6} | {'Mean':<8} | {'StdDev':<8} | {'Min':<6} | {'Max':<6}")
    print("-" * 85)
    for _, row in stats.iterrows():
        print(f"{row['Category']:20} | {int(row['File Count']):6d} | {row['Mean']:8.1f} | {row['Std Dev']:8.1f} | {int(row['Min']):6d} | {int(row['Max']):6d}")
    print("-" * 85)

    # --- 異常値（外れ値）の検知 ---
    # 平均 + 2σ (標準偏差の2倍) を超えるものを「異常に長い」と判定
    print("\n⚠️ 異常値の可能性があるファイル (平均 + 2σ 超え):")
    print("-" * 85)
    
    found_outliers = False
    for cat in stats['Category']:
        cat_stats = stats[stats['Category'] == cat].iloc[0]
        threshold = cat_stats['Mean'] + (2 * cat_stats['Std Dev'])
        
        outliers = df_all[(df_all['Category'] == cat) & (df_all['Frames'] > threshold)]
        
        for _, row in outliers.iterrows():
            print(f"[{cat}] {row['Frames']:4d} frames (閾値: {threshold:.1f}) | {row['Path']}")
            found_outliers = True
            
    if not found_outliers:
        print("特に目立った異常値は見つかりませんでした。")
    print("-" * 85)

if __name__ == "__main__":
    analyze_category_lengths()