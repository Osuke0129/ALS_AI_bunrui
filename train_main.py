import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from easyesn.PredictionESN import PredictionESN

# --- 1. 定数・パス設定 ---
# 学習データが格納されているディレクトリ
TRAINING_DATA_ROOT = r"C:\Users\admin\ai_study\easyesn\training_data"
# 学習済みモデルファイル
MODEL_PKL = r"C:\Users\admin\ai_study\easyesn\model\multimodal_final_v2.pkl"
# 結果の出力先
RESULT_DIR = r"C:\Users\admin\ai_study\easyesn\result_output"
os.makedirs(RESULT_DIR, exist_ok=True)

# 動作カテゴリの定義
CATEGORIES = {0: "chest", 1: "knees", 2: "change of position", 3: "pillow"}

# 推論パラメータ（超滑らか設定）
FPS = 25
WINDOW_SIZE = 100 
STEP_SIZE = 10  # 1フレームごとに計算（最高解像度）

# 骨格データの並び順
SKELETON_ORDER = [
    'left_elbow_angle', 'right_elbow_angle', 'torso_tilt',
    'dist_wrist_head_l', 'dist_wrist_head_r', 
    'dist_wrist_shoulder_l', 'dist_wrist_shoulder_r',
    'vel_wrist_l', 'vel_wrist_r',
    'left_knee_angle', 'right_knee_angle', 
    'dist_wrist_hip_l', 'dist_wrist_hip_r', 'dist_ankle_ankle'
]

# --- 2. 補助関数 ---

def apply_softmax(scores_matrix):
    """生スコアを0.0~1.0の確率に変換する"""
    exp_scores = np.exp(scores_matrix - np.max(scores_matrix, axis=1, keepdims=True))
    return exp_scores / (np.sum(exp_scores, axis=1, keepdims=True) + 1e-9)

def find_global_masters(root_dir, target_file_path):
    """学習データからDTWの基準となるデータを自動探索"""
    print(f"📂 基準データを探索中 (Target: {os.path.basename(target_file_path)})")
    body_raw_list, audio_raw_list, file_paths = [], [], []
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if f.endswith(".csv"):
                try:
                    df = pd.read_csv(os.path.join(root, f))
                    if df.shape[1] >= 31:
                        body_raw_list.append(df.iloc[:, :14].values.astype(np.float32))
                        audio_raw_list.append(df.iloc[:, 14:31].values.astype(np.float32))
                        file_paths.append(os.path.join(root, f))
                except: continue
    if not body_raw_list:
        df = pd.read_csv(target_file_path)
        body_raw_list.append(df.iloc[:, :14].values.astype(np.float32))
        audio_raw_list.append(df.iloc[:, 14:31].values.astype(np.float32))
        file_paths.append(target_file_path)
    idx_b = np.argmax([len(d) for d in body_raw_list])
    idx_a = np.argmax([len(d) for d in audio_raw_list])
    print(f"🔹 骨格基準: {os.path.relpath(file_paths[idx_b], root_dir)}")
    print(f"🔹 音声基準: {os.path.relpath(file_paths[idx_a], root_dir)}\n")
    return body_raw_list[idx_b], audio_raw_list[idx_a]

def trim_audio_peak_inference(df_window):
    """音のピーク区間の抽出"""
    audio_data = df_window.iloc[:, 14:].values
    audio_sum = np.sum(audio_data, axis=1)
    peak_idx = np.argmax(audio_sum)
    if audio_sum[peak_idx] < 0.1: return None
    return df_window.iloc[peak_idx:].reset_index(drop=True)

def align_data_original(target_data, master_data, input_dim):
    """DTWアライメント（伸縮同期）"""
    max_len = len(master_data)
    _, path = fastdtw(master_data, target_data, dist=euclidean)
    aligned = np.zeros((max_len, input_dim), dtype=np.float32)
    counts = np.zeros(max_len)
    for m_idx, t_idx in path:
        aligned[m_idx] += target_data[t_idx]
        counts[m_idx] += 1
    for j in range(max_len):
        if counts[j] > 0: aligned[j] /= counts[j]
        else: aligned[j] = aligned[j-1] if j > 0 else target_data[0]
    return aligned

# --- 3. メイン推論プロセス ---

def run_sequence_analysis_final_v3():
    target_path = input("解析したいCSVパスを入力してください: ").strip('"')
    if not os.path.exists(target_path): return

    print("📦 モデルをロード中...")
    with open(MODEL_PKL, "rb") as f:
        m_data = pickle.load(f)
    
    master_b, master_a = find_global_masters(TRAINING_DATA_ROOT, target_path)
    raw_df = pd.read_csv(target_path)

    print("🧠 リザバーネットワークを構築中...")
    esn_b = PredictionESN(n_input=14, n_reservoir=m_data['params']['body']['res'], n_output=4, leakingRate=m_data['params']['body']['lr'])
    esn_b._WOut = m_data["WOut_b"]
    esn_a = PredictionESN(n_input=17, n_reservoir=m_data['params']['sound']['res'], n_output=4, leakingRate=m_data['params']['sound']['lr'])
    esn_a._WOut = m_data["WOut_a"]

    time_stamps, score_history = [], {name: [] for name in CATEGORIES.values()}
    audio_cols = [c for c in raw_df.columns if c.startswith('v_')]

    print(f"🚀 高解像度・重み可変モードで解析開始（これには数分かかる場合があります）...")

    for start in range(0, len(raw_df) - WINDOW_SIZE, STEP_SIZE):
        end = start + WINDOW_SIZE
        window_df = raw_df.iloc[start:end].reset_index(drop=True)
        
        # 1. 骨格側の計算
        b_raw = window_df[SKELETON_ORDER].values.astype(np.float32)
        X_b = m_data["scalers"]["body"].transform(align_data_original(b_raw, master_b, 14))
        esn_b.resetState()
        out_b = np.dot(esn_b._WOut, esn_b.propagate(X_b, verbose=0)).T
        score_b = np.mean(out_b, axis=0) 

        # 2. 音声側の計算と統合（指示通りの重み設定）
        audio_peak_df = trim_audio_peak_inference(window_df)
        if audio_peak_df is not None:
            # --- 音声あり：音声(2.0) : 骨格(0.5) ---
            a_raw = audio_peak_df[audio_cols].values.astype(np.float32)
            X_a = m_data["scalers"]["sound"].transform(align_data_original(a_raw, master_a, 17))
            esn_a.resetState()
            out_a = np.dot(esn_a._WOut, esn_a.propagate(X_a, verbose=0)).T
            score_a = np.mean(out_a, axis=0)
            final_raw_score = (score_a * 2.0) + (score_b * 0.5)
        else:
            # --- 音声なし：骨格(2.0) 優先 ---
            final_raw_score = (score_b * 2.0)

        time_stamps.append(end / FPS)
        for i, name in CATEGORIES.items():
            score_history[name].append(float(final_raw_score[i]))

    # --- 4. 確立変換とスムージング（ガウス窓で究極になめらかに） ---
    df_raw = pd.DataFrame(score_history)
    probs_matrix = apply_softmax(df_raw.values)
    df_res = pd.DataFrame(probs_matrix, columns=list(CATEGORIES.values()))
    
    # window=35（約1.4秒分）のガウス窓で平滑化
    df_res_smooth = df_res.rolling(window=35, center=True, min_periods=1, win_type='gaussian').mean(std=12)

    # --- 5. 描画と保存 ---
    plt.figure(figsize=(12, 6), dpi=120)
    for name in CATEGORIES.values():
        plt.plot(time_stamps, df_res_smooth[name], label=name, lw=3, alpha=0.85)

    plt.title("Action Recognition Sequence (High-Res Smooth Waveform)", fontsize=14)
    plt.xlabel("Time (seconds)", fontsize=12)
    plt.ylabel("Probability (0.0 - 1.0)", fontsize=12)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(loc='upper right', frameon=True, shadow=True)

    target_name = os.path.basename(target_path).replace(".csv", "")
    save_path = os.path.join(RESULT_DIR, f"{target_name}_ultimate_wave.png")
    plt.savefig(save_path)
    
    # ログ保存
    df_res_smooth.insert(0, 'time_sec', time_stamps)
    log_path = os.path.join(RESULT_DIR, f"{target_name}_ultimate_log.csv")
    df_res_smooth.to_csv(log_path, index=False)
    
    print(f"\n✨ 解析完了！究極になめらかな波形を出力しました。")
    print(f"📊 グラフ: {save_path}")

if __name__ == "__main__":
    run_sequence_analysis_final_v3()