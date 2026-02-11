import pandas as pd
import numpy as np
import os
import pickle
import optuna
import matplotlib.pyplot as plt
import seaborn as sns
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
from easyesn.PredictionESN import PredictionESN

# ==========================================
# 0. 前処理関数（それぞれのファイルから移植）
# ==========================================

def trim_body_active(df, padding=15):
    """data.py のロジック：動きがある区間のみを抽出"""
    # 7, 8列目の動きを監視
    movement_active = (df.iloc[:, 7] + df.iloc[:, 8]) > 0.02
    active_indices = movement_active[movement_active].index
    if len(active_indices) == 0: 
        return None
    start_idx = max(0, active_indices[0] - padding)
    end_idx = min(len(df), active_indices[-1] + padding)
    return df.iloc[start_idx:end_idx+1].reset_index(drop=True)

def trim_audio_peak(df, n_audio=17):
    """dataset.py のロジック：音のピークから後ろを抽出"""
    audio_cols = df.iloc[:, 14:14+n_audio].apply(pd.to_numeric, errors='coerce').fillna(0).values
    row_abs_max = np.max(np.abs(audio_cols), axis=1)
    if np.all(row_abs_max == 0):
        return None
    peak_idx = np.argmax(row_abs_max)
    return df.iloc[peak_idx:].reset_index(drop=True)

# ==========================================
# 1. データロード & 個別のDTW同期
# ==========================================

def load_dual_modality_data(root_dir="./training_data"):
    categories = {"chest": 0, "knees": 1, "change of position": 2, "pillow": 3}
    body_raw_list = []
    audio_raw_list = []
    labels = []
    
    # 1. まず全ファイルを読み込み、それぞれの方式で切り出す
    print("🔍 各モダリティ独自のルールでデータを切り出し中...")
    for cat_name, label in categories.items():
        cat_path = os.path.join(root_dir, cat_name)
        if not os.path.exists(cat_path): continue
        for t_dir in os.listdir(cat_path):
            csv_path = os.path.join(cat_path, t_dir, "combined_input.csv")
            if os.path.exists(csv_path):
                raw_df = pd.read_csv(csv_path)
                
                b_df = trim_body_active(raw_df)
                a_df = trim_audio_peak(raw_df)
                
                # 両方の前処理が成功した場合のみ採用
                if b_df is not None and a_df is not None:
                    b_data = b_df.iloc[:, :14].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32)
                    a_data = a_df.iloc[:, 14:14+17].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32)
                    
                    body_raw_list.append(b_data)
                    audio_raw_list.append(a_data)
                    labels.append(label)

    # 2. それぞれのマスターテンプレート（最長）を決定
    max_len_b = max(len(d) for d in body_raw_list)
    max_len_a = max(len(d) for d in audio_raw_list)
    master_b = body_raw_list[np.argmax([len(d) for d in body_raw_list])]
    master_a = audio_raw_list[np.argmax([len(d) for d in audio_raw_list])]

    # 3. 個別にDTW同期
    print(f"📊 同期中... 骨格L_MAX: {max_len_b}, 音声L_MAX: {max_len_a}")
    X_b, X_a = [], []
    
    for b_target, a_target in zip(body_raw_list, audio_raw_list):
        # 骨格の同期
        _, path_b = fastdtw(master_b, b_target, dist=euclidean)
        aligned_b = np.zeros((max_len_b, 14), dtype=np.float32)
        counts_b = np.zeros(max_len_b)
        for m_idx, t_idx in path_b:
            aligned_b[m_idx] += b_target[t_idx]; counts_b[m_idx] += 1
        for j in range(max_len_b):
            if counts_b[j] > 0: aligned_b[j] /= counts_b[j]
            else: aligned_b[j] = aligned_b[j-1] if j > 0 else b_target[0]
        X_b.append(aligned_b)

        # 音声の同期
        _, path_a = fastdtw(master_a, a_target, dist=euclidean)
        aligned_a = np.zeros((max_len_a, 17), dtype=np.float32)
        counts_a = np.zeros(max_len_a)
        for m_idx, t_idx in path_a:
            aligned_a[m_idx] += a_target[t_idx]; counts_a[m_idx] += 1
        for j in range(max_len_a):
            if counts_a[j] > 0: aligned_a[j] /= counts_a[j]
            else: aligned_a[j] = aligned_a[j-1] if j > 0 else a_target[0]
        X_a.append(aligned_a)

    return np.array(X_b), np.array(X_a), np.array(labels), max_len_b, max_len_a, list(categories.keys())

# データ準備
X_b_raw, X_a_raw, y, L_MAX_B, L_MAX_A, class_names = load_dual_modality_data()

# 個別に標準化
sc_b, sc_a = StandardScaler(), StandardScaler()
X_b = sc_b.fit_transform(X_b_raw.reshape(-1, 14)).reshape(X_b_raw.shape).astype(np.float32)
X_a = sc_a.fit_transform(X_a_raw.reshape(-1, 17)).reshape(X_a_raw.shape).astype(np.float32)

# ラベルも個別に時間軸展開（One-hot）
y_oh_b = np.zeros((len(y), L_MAX_B, 4), dtype=np.float32)
y_oh_a = np.zeros((len(y), L_MAX_A, 4), dtype=np.float32)
for i, l in enumerate(y):
    y_oh_b[i, :, l] = 1.0
    y_oh_a[i, :, l] = 1.0

# ==========================================
# 2. 個別Optuna最適化
# ==========================================

def optimize_modality(X_data, Y_oh, input_dim, name):
    print(f"\n🚀 {name}モデルを単体最適化中...")
    def obj(trial):
        lr = trial.suggest_float("lr", 0.05, 0.9)
        res = trial.suggest_int("res", 500, 1500, step=100)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        accs = []
        for tr_idx, vl_idx in skf.split(np.arange(len(y)), y):
            m = PredictionESN(n_input=input_dim, n_reservoir=res, n_output=4, leakingRate=lr)
            m.fit(X_data[tr_idx], Y_oh[tr_idx], transientTime=0, verbose=0)
            preds = []
            for i in vl_idx:
                m.resetState()
                out = m.out_activation(np.dot(m._WOut, m.propagate(X_data[i], verbose=0)).T)
                preds.append(np.argmax(np.mean(out, axis=0)))
            accs.append(accuracy_score(y[vl_idx], preds))
        return np.mean(accs)
    
    study = optuna.create_study(direction="maximize")
    study.optimize(obj, n_trials=10)
    return study.best_params

best_b = optimize_modality(X_b, y_oh_b, 14, "骨格")
best_a = optimize_modality(X_a, y_oh_a, 17, "音声")

# ==========================================
# 3. 最終評価：10-Fold CV & 重み付き合算 (0.8:0.2)
# ==========================================

print("\n📊 最終交差検証 (10-Fold CV) 実行中...")
W_SOUND, W_BODY = 0.8, 0.2
skf_final = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
all_y_true, all_y_pred = [], []

for fold, (train_idx, val_idx) in enumerate(skf_final.split(np.arange(len(y)), y)):
    # 骨格脳の学習
    m_b = PredictionESN(n_input=14, n_reservoir=best_b['res'], n_output=4, leakingRate=best_b['lr'])
    m_b.fit(X_b[train_idx], y_oh_b[train_idx], transientTime=0, verbose=0)
    
    # 音声脳の学習
    m_a = PredictionESN(n_input=17, n_reservoir=best_a['res'], n_output=4, leakingRate=best_a['lr'])
    m_a.fit(X_a[train_idx], y_oh_a[train_idx], transientTime=0, verbose=0)
    
    for i in val_idx:
        # 骨格の意見
        m_b.resetState()
        prob_b = np.mean(m_b.out_activation(np.dot(m_b._WOut, m_b.propagate(X_b[i], verbose=0)).T), axis=0)
        
        # 音声の意見
        m_a.resetState()
        prob_a = np.mean(m_a.out_activation(np.dot(m_a._WOut, m_a.propagate(X_a[i], verbose=0)).T), axis=0)
        
        # 統合
        final_prob = (prob_a * W_SOUND) + (prob_b * W_BODY)
        all_y_pred.append(np.argmax(final_prob))
        all_y_true.append(y[i])

# 結果の可視化
print("\n✨ 統合システム最終成績:\n", classification_report(all_y_true, all_y_pred, target_names=class_names))

plt.figure(figsize=(10, 8), dpi=200)
sns.heatmap(confusion_matrix(all_y_true, all_y_pred), annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)
plt.title(f"Multimodal Fusion CM (S:{W_SOUND} B:{W_BODY})")
plt.savefig("./model/final_combined_confusion_matrix.png")

# モデル保存
with open("./model/multimodal_final_v2.pkl", "wb") as f:
    pickle.dump({
        "WOut_b": m_b._WOut,
        "WOut_a": m_a._WOut,
        "params": {"body": best_b, "sound": best_a},
        "scalers": {"body": sc_b, "sound": sc_a},
        "L_MAX": {"body": L_MAX_B, "sound": L_MAX_A},
        "weights": (W_SOUND, W_BODY)
    }, f)

print("\n✅ 全工程が完了しました！")