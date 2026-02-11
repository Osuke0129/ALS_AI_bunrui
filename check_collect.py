import pandas as pd
import os

def evaluate_recognition_system(csv_path, ground_truth, output_csv_name="evaluation_result.csv"):
    """
    CSVログを読み込み、指定された正解区間に基づいて定量評価を行うシステム。
    
    Parameters:
    - csv_path: 入力するCSVファイルのフルパス
    - ground_truth: 正解データのリスト [(開始秒, 終了秒, '正解の手順名'), ...]
    - output_csv_name: 評価結果を保存するファイル名
    """
    
    # 1. ファイルの存在確認
    if not os.path.exists(csv_path):
        print(f"エラー: ファイルが見つかりません -> {csv_path}")
        return

    # 2. データの読み込み
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"エラー: CSVの読み込みに失敗しました。 {e}")
        return

    # 3. 予測結果の算出
    # time_sec以外の列の中で、最も値が大きい列名を「予測結果」とする
    score_columns = [col for col in df.columns if col != 'time_sec']
    df['prediction'] = df[score_columns].idxmax(axis=1)

    # 4. 区間ごとの評価
    detailed_results = []
    summary_stats = {} # 手順ごとの集計用

    for start, end, label in ground_truth:
        # 指定範囲のデータを抽出 (開始 <= time < 終了)
        mask = (df['time_sec'] >= start) & (df['time_sec'] < end)
        segment = df.loc[mask].copy()
        
        if segment.empty:
            print(f"【警告】 {start}s - {end}s の範囲にデータがありません。スキップします。")
            continue
            
        total_in_segment = len(segment)
        correct_in_segment = (segment['prediction'] == label).sum()
        accuracy = (correct_in_segment / total_in_segment) * 100
        
        # 詳細リストに追加
        detailed_results.append({
            '開始(s)': start,
            '終了(s)': end,
            '正解手順': label,
            'データ数': total_in_segment,
            '正解数': correct_in_segment,
            '正解率(%)': round(accuracy, 2)
        })

        # 手順ごとの累計を計算
        if label not in summary_stats:
            summary_stats[label] = {'total': 0, 'correct': 0}
        summary_stats[label]['total'] += total_in_segment
        summary_stats[label]['correct'] += correct_in_segment

    # 5. コンソールへの結果出力
    print("\n" + "="*70)
    print(f"{'区間 (秒)':<15} | {'正解手順':<20} | {'正解率':<10}")
    print("-" * 70)
    
    total_samples = 0
    total_correct = 0

    for res in detailed_results:
        time_range = f"{res['開始(s)']} - {res['終了(s)']}"
        print(f"{time_range:<15} | {res['正解手順']:<20} | {res['正解率(%)']:>8.1f}%")
        
    print("-" * 70)
    print("\n【手順別 合計評価】")
    for label, counts in summary_stats.items():
        acc = (counts['correct'] / counts['total']) * 100
        print(f"- {label:<18}: {counts['correct']:>4} / {counts['total']:>4} 正解 ({acc:>6.1f}%)")
        total_samples += counts['total']
        total_correct += counts['correct']

    overall_acc = (total_correct / total_samples) * 100 if total_samples > 0 else 0
    print("-" * 70)
    print(f"全体の正解率: {overall_acc:.2f}% (対象データ総数: {total_samples})")
    print("="*70 + "\n")

    # 6. 結果のCSV保存
    res_df = pd.DataFrame(detailed_results)
    res_df.to_csv(output_csv_name, index=False, encoding='utf-8-sig')
    print(f"詳細レポートを保存しました: {output_csv_name}")


# ==========================================
# メイン実行ブロック
# ==========================================
if __name__ == "__main__":
    # --- 設定エリア ---
    
    # 1. ログファイルのパスを指定
    # フォルダパスとファイル名を結合
    directory = r"C:\Users\admin\ai_study\easyesn\result_output"
    filename = "combined_with_audio_fixed_skeleton_only_log.csv"
    target_path = os.path.join(directory, filename)

    # 2. 正解データの設定 (開始秒, 終了秒, 正解ラベル)
    # ※ラベル名はCSVのヘッダー名と一致させてください
    # 例： 'chest', 'knees', 'change of position', 'pillow'
    ground_truth_config = [
        (55.0, 83.0, 'chest'),
        (84.0, 106.0, 'knees'),
        (108.0, 114.0, 'pillow'),
        (115.0, 122.0, 'knees'),
        (123.0, 138.0, 'change of position'),
        (160.0, 176.0, 'pillow'),
        # 必要に応じてここに追加してください
    ]

    # システム実行
    evaluate_recognition_system(target_path, ground_truth_config)