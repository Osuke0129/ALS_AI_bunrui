import os
import pickle
import numpy as np
import pandas as pd
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from easyesn.PredictionESN import PredictionESN

# --- 1. 定数・パス設定 ---
TRAINING_DATA_ROOT = r"C:\Users\admin\ai_study\easyesn\training_data"
MODEL_PKL = r"C:\Users\admin\ai_study\easyesn\model\multimodal_final_v2.pkl"
CATEGORIES = {0: "chest", 1: "knees", 2: "change of position", 3: "pillow"}

# --- 2. 前処理関数 (学習ロジック準拠) ---
def trim_body_active(df, padding=15):
    """動きがある区間のみを抽出"""
    movement_active = (df.iloc[:, 7] + df.iloc[:, 8]) > 0.02
    active_indices = movement_active[movement_active].index
    if len(active_indices) == 0: return None
    start_idx = max(0, active_indices[0] - padding)
    end_idx = min(len(df), active_indices[-1] + padding)
    return df.iloc[start_idx:end_idx+1].reset_index(drop=True)

def trim_audio_peak(df, n_audio=17):
    """音のピークから後ろを抽出"""
    audio_cols = df.iloc[:, 14:14+n_audio].apply(pd.to_numeric, errors='coerce').fillna(0).values
    row_abs_max = np.max(np.abs(audio_cols), axis=1)
    if np.all(row_abs_max == 0): return None
    peak_idx = np.argmax(row_abs_max)
    return df.iloc[peak_idx:].reset_index(drop=True)

# --- 3. グローバルマスター（最長データ）の探索 ---
def find_global_masters(root_dir):
    print(f"📂 全手順（{root_dir}）から基準データを探索中...")
    body_raw_list, audio_raw_list = [], []
    for root, dirs, files in os.walk(root_dir):
        if "combined_input.csv" in files:
            csv_path = os.path.join(root, "combined_input.csv")
            try:
                raw_df = pd.read_csv(csv_path)
                b_df, a_df = trim_body_active(raw_df), trim_audio_peak(raw_df)
                if b_df is not None and a_df is not None:
                    body_raw_list.append(b_df.iloc[:, :14].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32))
                    audio_raw_list.append(a_df.iloc[:, 14:14+17].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32))
            except: continue
    if not body_raw_list: raise FileNotFoundError("トレーニングデータが見つかりません。")
    m_b = body_raw_list[np.argmax([len(d) for d in body_raw_list])]
    m_a = audio_raw_list[np.argmax([len(d) for d in audio_raw_list])]
    print(f"✅ 基準確定 - 骨格MAX: {len(m_b)}, 音声MAX: {len(m_a)}")
    return m_b, m_a

# --- 4. DTW同期関数 ---
def align_data(target_data, master_data, input_dim):
    max_len = len(master_data)
    _, path = fastdtw(master_data, target_data, dist=euclidean)
    aligned, counts = np.zeros((max_len, input_dim), dtype=np.float32), np.zeros(max_len)
    for m_idx, t_idx in path:
        aligned[m_idx] += target_data[t_idx]; counts[m_idx] += 1
    for j in range(max_len):
        if counts[j] > 0: aligned[j] /= counts[j]
        else: aligned[j] = aligned[j-1] if j > 0 else target_data[0]
    return aligned

# --- 5. メイン推論実行 ---
def run_inference():
    target_path = input("解析したいCSVのフルパスを入力してください: ").strip('"')
    if not os.path.exists(target_path): return

    print("📦 モデルをロード中...")
    with open(MODEL_PKL, "rb") as f:
        m_data = pickle.load(f)
    
    master_b, master_a = find_global_masters(TRAINING_DATA_ROOT)
    
    raw_df = pd.read_csv(target_path)
    b_trimmed, a_trimmed = trim_body_active(raw_df), trim_audio_peak(raw_df)
    if b_trimmed is None or a_trimmed is None:
        print("❌ データの切り出しに失敗しました。")
        return

    b_data = b_trimmed.iloc[:, :14].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32)
    a_data = a_trimmed.iloc[:, 14:14+17].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32)

    print("📏 DTW同期中...")
    aligned_b = align_data(b_data, master_b, 14)
    aligned_a = align_data(a_data, master_a, 17)

    X_b = m_data["scalers"]["body"].transform(aligned_b).astype(np.float32)
    X_a = m_data["scalers"]["sound"].transform(aligned_a).astype(np.float32)

    print("🧠 推論を実行中...")
    
    # 骨格脳 (1515次元)
    esn_b = PredictionESN(n_input=14, n_reservoir=m_data['params']['body']['res'], 
                          n_output=4, leakingRate=m_data['params']['body']['lr'])
    esn_b._WOut = m_data["WOut_b"]
    esn_b.resetState()
    
    # 修正: states_b は (1515, 561) で返るため、転置せずにそのまま dot 計算
    states_b = esn_b.propagate(X_b, verbose=0) 
    out_b_raw = np.dot(esn_b._WOut, states_b) # (4, 1515) @ (1515, 561) = (4, 561)
    
    # 修正: (4, 561) を転置して (561, 4) にし、時間軸(axis=0)で平均をとって (4,) にする
    prob_b = np.mean(esn_b.out_activation(out_b_raw.T), axis=0)

    # 音声脳 (1118次元)
    esn_a = PredictionESN(n_input=17, n_reservoir=m_data['params']['sound']['res'], 
                          n_output=4, leakingRate=m_data['params']['sound']['lr'])
    esn_a._WOut = m_data["WOut_a"]
    esn_a.resetState()
    
    states_a = esn_a.propagate(X_a, verbose=0)
    out_a_raw = np.dot(esn_a._WOut, states_a) 
    prob_a = np.mean(esn_a.out_activation(out_a_raw.T), axis=0)

    # 統合 (音声80%:骨格20% の重みを適用)
    w_sound, w_body = m_data["weights"] 
    final_prob = (prob_a * w_sound) + (prob_b * w_body)
    
    pred_idx = np.argmax(final_prob)

    print("\n" + "★" * 40)
    print(f" 推定フェーズ: {CATEGORIES[pred_idx].upper()}")
    print("★" * 40)
    for i, name in CATEGORIES.items():
        mark = "▶" if i == pred_idx else "  "
        print(f"{mark} {name:20}: {final_prob[i]:.4f}")
    print("-" * 40)

if __name__ == "__main__":
    run_inference()