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
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler
from easyesn.PredictionESN import PredictionESN

# ==========================================
# 0. 設定：スライドウィンドウ & パラメータ
# ==========================================
WINDOW_SIZE = 100   
STRIDE = 50        
N_SOUND = 17       
CATEGORIES = ["chest", "knees", "change of position", "pillow"]
OUTPUT_DIR = "./model/results_audio_only_filtered"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("./model", exist_ok=True)

# パルス判定のしきい値（この値以上の値がウィンドウ内にあれば採用）
PULSE_THRESHOLD = 0.01 

# ==========================================
# 1. 最長データを基準（マスター）として取得
# ==========================================
def find_absolute_master(root_dir):
    print("🔍 ステップ1: 音声データの最長データを探索中...")
    max_len = 0
    master_a = None

    for cat in CATEGORIES:
        cat_path = os.path.join(root_dir, cat)
        if not os.path.exists(cat_path): continue
        for t_dir in os.listdir(cat_path):
            csv_path = os.path.join(cat_path, t_dir, "combined_input.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                a_data = df.iloc[:, 14:14+N_SOUND].apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
                if len(a_data) > max_len:
                    max_len = len(a_data)
                    master_a = a_data
    
    print(f"✅ 基準長(L_MAX): {max_len} を決定しました。")
    return master_a, max_len

# ==========================================
# 2. DTW同期 ➔ パルスが含まれるウィンドウのみ抽出
# ==========================================
def process_audio_data_filtered(csv_path, label_idx, master_a, L_MAX):
    df = pd.read_csv(csv_path)
    a_target = df.iloc[:, 14:14+N_SOUND].apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
    
    # DTWで正規化
    _, path = fastdtw(master_a, a_target, dist=euclidean)
    aligned_a = np.zeros((L_MAX, N_SOUND), dtype=np.float32)
    counts = np.zeros(L_MAX)
    
    for m_idx, t_idx in path:
        aligned_a[m_idx] += a_target[t_idx]
        counts[m_idx] += 1
    
    for j in range(L_MAX):
        if counts[j] > 0: aligned_a[j] /= counts[j]
        elif j > 0: aligned_a[j] = aligned_a[j-1]

    # ウィンドウ切り出し ＋ パルスチェック
    wins_a, lbs = [], []
    for start in range(0, L_MAX - WINDOW_SIZE + 1, STRIDE):
        window = aligned_a[start:start + WINDOW_SIZE]
        
        # 【修正ポイント】ウィンドウ内に最大値がしきい値以上のパルスがあるか確認
        if np.max(window) >= PULSE_THRESHOLD:
            wins_a.append(window)
            lbs.append(label_idx)
            
    return wins_a, lbs

# ==========================================
# 3. データセット構築 ＆ 標準化
# ==========================================
m_a, L_MAX = find_absolute_master("./training_data")
X_a_list, y_list = [], []

print("📂 ステップ2: パルス抽出 ＆ スライドウィンドウ生成中...")
for idx, cat_name in enumerate(CATEGORIES):
    cat_path = os.path.join("./training_data", cat_name)
    if not os.path.exists(cat_path): continue
    for t_dir in os.listdir(cat_path):
        csv_path = os.path.join(cat_path, t_dir, "combined_input.csv")
        if os.path.exists(csv_path):
            wa, lbs = process_audio_data_filtered(csv_path, idx, m_a, L_MAX)
            X_a_list.extend(wa)
            y_list.extend(lbs)

X_a_raw = np.array(X_a_list, dtype=np.float32)
y = np.array(y_list)

print(f"📊 抽出されたウィンドウ総数: {len(y)}")

# 音声用StandardScaler
sc_a = StandardScaler()
X_a_sc = sc_a.fit_transform(X_a_raw.reshape(-1, N_SOUND)).reshape(X_a_raw.shape)

# One-hotラベル
y_oh = np.zeros((len(y), WINDOW_SIZE, 4), dtype=np.float32)
for i, l in enumerate(y):
    y_oh[i, :, l] = 1.0

# ==========================================
# 4. Optuna によるハイパーパラメータ最適化
# ==========================================
def optimize_esn_audio(X_data, input_dim):
    print(f"\n🚀 ステップ3: 音声用ESNの最適化を開始...")
    def objective(trial):
        # 探索範囲を少し広めに設定
        lr = trial.suggest_float("lr", 0.1, 0.5) 
        res = trial.suggest_int("res", 300, 600, step=100) 
        
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        accs = []
        for tr_idx, vl_idx in skf.split(np.zeros(len(y)), y):
            model = PredictionESN(n_input=input_dim, n_reservoir=res, n_output=4, leakingRate=lr)
            model.fit(X_data[tr_idx], y_oh[tr_idx], transientTime=0, verbose=0)
            preds = []
            for i in vl_idx:
                model.resetState()
                out = model.out_activation(np.dot(model._WOut, model.propagate(X_data[i], verbose=0)).T)
                preds.append(np.argmax(np.mean(out, axis=0)))
            accs.append(accuracy_score(y[vl_idx], preds))
        return np.mean(accs)

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10) # 試行回数を少し増やしました
    return study.best_params

best_a = optimize_esn_audio(X_a_sc, N_SOUND)

# ==========================================
# 5. 最終学習 ＆ 混同行列保存
# ==========================================
print("\n📊 ステップ4: 最終モデルの構築と評価...")
final_m_a = PredictionESN(n_input=N_SOUND, n_reservoir=best_a['res'], n_output=4, leakingRate=best_a['lr'])
final_m_a.fit(X_a_sc, y_oh, transientTime=0, verbose=1)

all_pred = []
for i in range(len(y)):
    final_m_a.resetState()
    out = final_m_a.out_activation(np.dot(final_m_a._WOut, final_m_a.propagate(X_a_sc[i], verbose=0)).T)
    all_pred.append(np.argmax(np.mean(out, axis=0)))

plt.figure(figsize=(10, 8), dpi=300)
cm = confusion_matrix(y, all_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=CATEGORIES, yticklabels=CATEGORIES)
plt.title("Filtered Audio Confusion Matrix")
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_filtered.png"))

# ==========================================
# 6. 保存
# ==========================================
model_pack = {
    "WOut_a": final_m_a._WOut,
    "scalers": {"sound": sc_a},
    "params": {"sound": {"res": best_a['res'], "lr": best_a['lr']}},
    "class_names": CATEGORIES,
    "master_template_a": m_a,
    "L_MAX": L_MAX,
    "window_size": WINDOW_SIZE,
    "pulse_threshold": PULSE_THRESHOLD
}

with open("./model/audio_filtered_final.pkl", "wb") as f:
    pickle.dump(model_pack, f)

print(f"\n✨ 学習完了！'audio_filtered_final.pkl' を保存しました。")