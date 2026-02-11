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
# 学習済みモデルファイル（※骨格モデルが保存されているファイルを指定してください）
MODEL_PKL = r"C:\Users\admin\ai_study\easyesn\model\body_only_model.pkl" 
# 結果（グラフ・CSV）の出力先
RESULT_DIR = r"C:\Users\admin\ai_study\easyesn\result_output"
os.makedirs(RESULT_DIR, exist_ok=True)

# 動作カテゴリ
CATEGORIES = {0: "chest", 1: "knees", 2: "change of position", 3: "pillow"}

# 推論パラメータ（25FPS想定）
FPS = 25
WINDOW_SIZE = 100 
STEP_SIZE = 10 

# 骨格データの並び順（14次元）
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

def find_global_skeleton_master(root_dir, target_file_path):
    """学習データから骨格のDTW基準データを探索"""
    print(f"📂 骨格基準データを探索中...")
    body_raw_list, file_paths = [], []
    for root, dirs, files in os.walk(root_dir):
        for f in files:
            if f.endswith(".csv"):
                try:
                    df = pd.read_csv(os.path.join(root, f))
                    # 指定された骨格列が存在するか確認して抽出
                    if all(col in df.columns for col in SKELETON_ORDER):
                        body_raw_list.append(df[SKELETON_ORDER].values.astype(np.float32))
                        file_paths.append(os.path.join(root, f))
                except: continue
    
    if not body_raw_list:
        print("⚠️ 学習データが見つからないため、入力ファイルを暫定基準にします。")
        df = pd.read_csv(target_file_path)
        body_raw_list.append(df[SKELETON_ORDER].values.astype(np.float32))
        file_paths.append(target_file_path)

    # 最も長いデータをマスターとして採用
    idx_b = np.argmax([len(d) for d in body_raw_list])
    print(f"🔹 骨格基準ファイル: {os.path.relpath(file_paths[idx_b], root_dir)}\n")
    return body_raw_list[idx_b]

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

def run_skeleton_only_analysis():
    # 入力パスの受け取り
    target_path = input("解析したいCSVパスを入力してください: ").strip('"')
    if not os.path.exists(target_path): 
        print("❌ ファイルが見つかりません。")
        return

    # モデルの読み込み
    print("📦 骨格モデルをロード中...")
    with open(MODEL_PKL, "rb") as f:
        m_data = pickle.load(f)
    
    # パラメータの抽出
    params = m_data.get('best_params', {'n_reservoir': 1000, 'leakingRate': 0.3})
    master_b = find_global_skeleton_master(TRAINING_DATA_ROOT, target_path)
    raw_df = pd.read_csv(target_path)

    # ネットワーク構築
    print("🧠 骨格リザバーネットワークを構築中...")
    # 骨格専用 ESN (14入力)
    esn_b = PredictionESN(n_input=14, n_reservoir=params['n_reservoir'], n_output=4, leakingRate=params['leakingRate'])
    # モデル内の WOut_b または WOut を使用
    esn_b._WOut = m_data.get("WOut_b", m_data.get("WOut")) 

    time_stamps, score_history = [], {name: [] for name in CATEGORIES.values()}

    print(f"🚀 骨格のみの解析を開始（高解像度・CSVログ生成）...")

    # スライディングウィンドウで推論
    for start in range(0, len(raw_df) - WINDOW_SIZE, STEP_SIZE):
        end = start + WINDOW_SIZE
        window_df = raw_df.iloc[start:end].reset_index(drop=True)
        
        # 骨格データの抽出
        b_raw = window_df[SKELETON_ORDER].values.astype(np.float32)
        
        # 同期処理
        aligned_b = align_data_original(b_raw, master_b, 14)
        
        # スケーリング（骨格用のスケーラーがあれば適用、なければそのまま）
        # ※前回のValueErrorを避けるため、14次元対応のスケーラーか確認
        if "scaler_b" in m_data:
            X_b = m_data["scaler_b"].transform(aligned_b)
        elif "scaler" in m_data and m_data["scaler"].n_features_in_ == 14:
            X_b = m_data["scaler"].transform(aligned_b)
        else:
            X_b = aligned_b # スケーラーがない、または次元が合わない場合はそのまま
        
        # 予測実行
        esn_b.resetState()
        states = esn_b.propagate(X_b, verbose=0)
        out_b = esn_b.out_activation(np.dot(esn_b._WOut, states).T)
        final_raw_score = np.mean(out_b, axis=0)

        time_stamps.append(end / FPS)
        for i, name in CATEGORIES.items():
            score_history[name].append(float(final_raw_score[i]))

    # --- 4. 確率変換とスムージング ---
    df_raw = pd.DataFrame(score_history)
    probs_matrix = apply_softmax(df_raw.values)
    df_res = pd.DataFrame(probs_matrix, columns=list(CATEGORIES.values()))
    
    # ガウス窓で平滑化
    df_res_smooth = df_res.rolling(window=35, center=True, min_periods=1, win_type='gaussian').mean(std=12)

    # --- 5. 描画とCSV保存 ---
    target_name = os.path.basename(target_path).replace(".csv", "")
    
    # CSVログの保存
    df_log = df_res_smooth.copy()
    df_log.insert(0, 'time_sec', time_stamps)
    log_path = os.path.join(RESULT_DIR, f"{target_name}_skeleton_only_log.csv")
    df_log.to_csv(log_path, index=False)
    
    # グラフの作成
    plt.figure(figsize=(12, 6), dpi=120)
    for name in CATEGORIES.values():
        plt.plot(time_stamps, df_res_smooth[name], label=name, lw=3, alpha=0.85)

    plt.title(f"Skeleton Action Recognition: {target_name}", fontsize=14)
    plt.xlabel("Time (seconds)", fontsize=12)
    plt.ylabel("Probability (0.0 - 1.0)", fontsize=12)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle='--', alpha=0.3)
    plt.legend(loc='upper right', frameon=True, shadow=True)

    # 画像の保存
    save_path = os.path.join(RESULT_DIR, f"{target_name}_skeleton_only_wave.png")
    plt.savefig(save_path)
    
    print(f"\n✨ 解析が完了しました！")
    print(f"📊 グラフ画像: {save_path}")
    print(f"📁 スコアCSVログ: {log_path}")

if __name__ == "__main__":
    run_skeleton_only_analysis()