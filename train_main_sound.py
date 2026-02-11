import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from easyesn.PredictionESN import PredictionESN

# --- 1. 定数・パス設定 ---
# 学習データが格納されているルート（DTWの基準探索用）
TRAINING_DATA_ROOT = r"C:\Users\admin\ai_study\easyesn\training_data"
# 学習済みモデルファイル（音声専用）
MODEL_PKL = r"C:\Users\admin\ai_study\easyesn\model\sound_pulse_final_model.pkl"
# 結果（グラフ・CSV）の出力先
RESULT_DIR = r"C:\Users\admin\ai_study\easyesn\result_output"
os.makedirs(RESULT_DIR, exist_ok=True)

# 動作カテゴリ
CATEGORIES = {0: "chest", 1: "knees", 2: "change of position", 3: "pillow"}

# 推論パラメータ（25FPS想定）
FPS = 25
WINDOW_SIZE = 100 
STEP_SIZE = 10 

# --- 2. 補助関数 ---

def apply_softmax(scores_matrix):
    """生スコアを0.0~1.0の確率に変換する"""
    exp_scores = np.exp(scores_matrix - np.max(scores_matrix, axis=1, keepdims=True))
    return exp_scores / (np.sum(exp_scores, axis=1, keepdims=True) + 1e-9)

def find_global_audio_master(root_dir, target_file_path):
    """学習データから音声のDTW基準データを探索"""
    print(f"📂 音声基準データを探索中...")
    audio_raw_list, file_paths = [], []
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if f.endswith(".csv"):
                try:
                    df = pd.read_csv(os.path.join(root, f))
                    # 14列目から31列目（音声特徴量）を抽出
                    if df.shape[1] >= 31:
                        audio_raw_list.append(df.iloc[:, 14:31].values.astype(np.float32))
                        file_paths.append(os.path.join(root, f))
                except: continue
    
    if not audio_raw_list:
        print("⚠️ 学習データが見つからないため、入力ファイルを暫定基準にします。")
        df = pd.read_csv(target_file_path)
        audio_raw_list.append(df.iloc[:, 14:31].values.astype(np.float32))
        file_paths.append(target_file_path)

    # 最も長いデータをマスターとして採用
    idx_a = np.argmax([len(d) for d in audio_raw_list])
    print(f"🔹 音声基準ファイル: {os.path.relpath(file_paths[idx_a], root_dir)}\n")
    return audio_raw_list[idx_a]

def align_data_original(target_data, master_data, input_dim):
    """DTWによる時間軸同期"""
    max_len = len(master_data)
    _, path = fastdtw(master_data, target_data, dist=euclidean)
    aligned = np.zeros((max_len, input_dim), dtype=np.float32)
    counts = np.zeros(max_len)
    for m_idx, t_idx in path:
        aligned[m_idx] += target_data[t_idx]
        counts[m_idx] += 1
    for j in range(max_len):
        if counts[j] > 0: 
            aligned[j] /= counts[j]
        else: 
            aligned[j] = aligned[j-1] if j > 0 else target_data[0]
    return aligned

# --- 3. メイン推論プロセス ---

def run_audio_only_analysis():
    # 入力パスの受け取り
    target_path = input("解析したいCSVパスを入力してください: ").strip('"')
    if not os.path.exists(target_path): 
        print("❌ ファイルが見つかりません。")
        return

    # モデルの読み込み
    print("📦 モデルをロード中...")
    with open(MODEL_PKL, "rb") as f:
        m_data = pickle.load(f)
    
    # パラメータの抽出
    params = m_data.get('best_params', {'n_reservoir': 1000, 'leakingRate': 0.3})
    master_a = find_global_audio_master(TRAINING_DATA_ROOT, target_path)
    raw_df = pd.read_csv(target_path)

    # ネットワーク構築
    print("🧠 音声リザバーネットワークを構築中...")
    esn_a = PredictionESN(n_input=17, n_reservoir=params['n_reservoir'], n_output=4, leakingRate=params['leakingRate'])
    esn_a._WOut = m_data.get("WOut") 

    time_stamps, score_history = [], {name: [] for name in CATEGORIES.values()}
    # 列名の取得（14列目〜31列目）
    audio_cols = raw_df.columns[14:31].tolist()

    print(f"🚀 音声のみの解析を開始（高解像度・CSVログ生成）...")

    # スライディングウィンドウで推論
    for start in range(0, len(raw_df) - WINDOW_SIZE, STEP_SIZE):
        end = start + WINDOW_SIZE
        window_df = raw_df.iloc[start:end].reset_index(drop=True)
        
        a_raw = window_df[audio_cols].values.astype(np.float32)
        
        # 無音判定（最大振幅が極めて小さい場合はスキップ）
        if np.max(np.abs(a_raw)) < 0.005:
            final_raw_score = np.zeros(4)
        else:
            # 同期処理
            aligned_a = align_data_original(a_raw, master_a, 17)
            
            # スケーリング（学習時のStandardScalerを使用）
            if "scaler" in m_data:
                X_a = m_data["scaler"].transform(aligned_a)
            else:
                X_a = aligned_a
            
            # 予測実行
            esn_a.resetState()
            states = esn_a.propagate(X_a, verbose=0)
            out_a = esn_a.out_activation(np.dot(esn_a._WOut, states).T)
            final_raw_score = np.mean(out_a, axis=0)

        time_stamps.append(end / FPS)
        for i, name in CATEGORIES.items():
            score_history[name].append(float(final_raw_score[i]))

    # --- 4. 確率変換とスムージング ---
    df_raw = pd.DataFrame(score_history)
    probs_matrix = apply_softmax(df_raw.values)
    df_res = pd.DataFrame(probs_matrix, columns=list(CATEGORIES.values()))
    
    # ガウス窓で平滑化（波形を究極になめらかにする）
    df_res_smooth = df_res.rolling(window=35, center=True, min_periods=1, win_type='gaussian').mean(std=12)

    # --- 5. 描画とCSV保存 ---
    target_name = os.path.basename(target_path).replace(".csv", "")
    
    # CSVログの保存（スコアの二次利用に便利）
    df_log = df_res_smooth.copy()
    df_log.insert(0, 'time_sec', time_stamps)
    log_path = os.path.join(RESULT_DIR, f"{target_name}_audio_only_log.csv")
    df_log.to_csv(log_path, index=False)
    
    # グラフの作成
    plt.figure(figsize=(12, 6), dpi=120)
    for name in CATEGORIES.values():
        plt.plot(time_stamps, df_res_smooth[name], label=name, lw=3, alpha=0.85)

    plt.title(f"Audio Action Recognition: {target_name}", fontsize=14)
    plt.xlabel("Time (seconds)", fontsize=12)
    plt.ylabel("Probability (0.0 - 1.0)", fontsize=12)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(loc='upper right', frameon=True, shadow=True)

    # 画像の保存
    save_path = os.path.join(RESULT_DIR, f"{target_name}_audio_only_wave.png")
    plt.savefig(save_path)
    
    print(f"\n✨ 解析が完了しました！")
    print(f"📊 グラフ画像: {save_path}")
    print(f"📁 スコアCSVログ: {log_path}")

if __name__ == "__main__":
    run_audio_only_analysis()