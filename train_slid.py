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
# 0. 設定：スライドウィンドウ & パラメータ
# ==========================================
WINDOW_SIZE = 100   # 窓幅：3秒 (25fps * 3)
STRIDE = 50        # ストライド：1秒
N_BODY = 14        # 骨格14次元
N_SOUND = 17       # 音声パルス17次元
CATEGORIES = ["chest", "knees", "change of position", "pillow"]
OUTPUT_DIR = "./model/results_multimodal_final"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("./model", exist_ok=True)

# ==========================================
# 1. 最長データを基準（マスター）として取得
# ==========================================
def find_absolute_masters(root_dir):
    print("🔍 ステップ1: 全手順の中から最長データを探索中...")
    max_len = 0
    master_b = None
    master_a = None

    for cat in CATEGORIES:
        cat_path = os.path.join(root_dir, cat)
        if not os.path.exists(cat_path): continue
        for t_dir in os.listdir(cat_path):
            csv_path = os.path.join(cat_path, t_dir, "combined_input.csv")
            if os.path.exists(csv_path):
                df = pd.read_csv(csv_path)
                # 骨格(0:14)と音声(14:31)を分離
                b_data = df.iloc[:, :N_BODY].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32)
                a_data = df.iloc[:, N_BODY:N_BODY+N_SOUND].apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
                if len(b_data) > max_len:
                    max_len = len(b_data)
                    master_b = b_data
                    master_a = a_data
    
    print(f"✅ 基準長(L_MAX): {max_len} を決定しました。")
    return master_b, master_a, max_len

# ==========================================
# 2. DTW同期 ➔ スライドウィンドウ処理 (骨格・音声同時)
# ==========================================
def process_dual_data(csv_path, label_idx, masters, L_MAX):
    df = pd.read_csv(csv_path)
    b_target = df.iloc[:, :N_BODY].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32)
    a_target = df.iloc[:, N_BODY:N_BODY+N_SOUND].apply(pd.to_numeric, errors='coerce').fillna(0).values.astype(np.float32)
    
    # 個別にDTWで正規化する関数
    def align(master, target, dim):
        _, path = fastdtw(master, target, dist=euclidean)
        aligned = np.zeros((L_MAX, dim), dtype=np.float32)
        counts = np.zeros(L_MAX)
        for m_idx, t_idx in path:
            aligned[m_idx] += target[t_idx]
            counts[m_idx] += 1
        for j in range(L_MAX):
            if counts[j] > 0: aligned[j] /= counts[j]
            elif j > 0: aligned[j] = aligned[j-1]
        return aligned

    b_aligned = align(masters[0], b_target, N_BODY)
    a_aligned = align(masters[1], a_target, N_SOUND)

    # 同期した正規化データからウィンドウを切り出す
    wins_b, wins_a, lbs = [], [], []
    for start in range(0, L_MAX - WINDOW_SIZE + 1, STRIDE):
        wins_b.append(b_aligned[start:start + WINDOW_SIZE])
        wins_a.append(a_aligned[start:start + WINDOW_SIZE])
        lbs.append(label_idx)
    return wins_b, wins_a, lbs

# ==========================================
# 3. データセット構築 ＆ 標準化
# ==========================================
m_b, m_a, L_MAX = find_absolute_masters("./training_data")
X_b_list, X_a_list, y_list = [], [], []

print("📂 ステップ2: DTW同期 ＆ マルチモーダル・スライドウィンドウ生成中...")
for idx, cat_name in enumerate(CATEGORIES):
    cat_path = os.path.join("./training_data", cat_name)
    if not os.path.exists(cat_path): continue
    for t_dir in os.listdir(cat_path):
        csv_path = os.path.join(cat_path, t_dir, "combined_input.csv")
        if os.path.exists(csv_path):
            wb, wa, lbs = process_dual_data(csv_path, idx, (m_b, m_a), L_MAX)
            X_b_list.extend(wb)
            X_a_list.extend(wa)
            y_list.extend(lbs)

X_b_raw = np.array(X_b_list, dtype=np.float32)
X_a_raw = np.array(X_a_list, dtype=np.float32)
y = np.array(y_list)

# 個別にStandardScalerを適用
sc_b, sc_a = StandardScaler(), StandardScaler()
X_b_sc = sc_b.fit_transform(X_b_raw.reshape(-1, N_BODY)).reshape(X_b_raw.shape)
X_a_sc = sc_a.fit_transform(X_a_raw.reshape(-1, N_SOUND)).reshape(X_a_raw.shape)

# One-hotラベル生成
y_oh = np.zeros((len(y), WINDOW_SIZE, 4), dtype=np.float32)
for i, l in enumerate(y):
    y_oh[i, :, l] = 1.0

# ==========================================
# 4. Optuna によるハイパーパラメータ最適化
# ==========================================
def optimize_esn(X_data, name, input_dim):
    print(f"\n🚀 ステップ3: {name}用ESNの最適化を開始...")
    def objective(trial):
        lr = trial.suggest_float("lr", 0.1, 0.5)
        res = trial.suggest_int("res", 300, 600, step=100) # メモリ配慮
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
    study.optimize(objective, n_trials=8)
    return study.best_params

best_b = optimize_esn(X_b_sc, "骨格", N_BODY)
best_a = optimize_esn(X_a_sc, "音声", N_SOUND)

# ==========================================
# 5. 最終学習 ＆ 混同行列保存
# ==========================================
print("\n📊 ステップ4: 最終モデルの構築と評価...")
final_m_b = PredictionESN(n_input=N_BODY, n_reservoir=best_b['res'], n_output=4, leakingRate=best_b['lr'])
final_m_b.fit(X_b_sc, y_oh, transientTime=0, verbose=1)

final_m_a = PredictionESN(n_input=N_SOUND, n_reservoir=best_a['res'], n_output=4, leakingRate=best_a['lr'])
final_m_a.fit(X_a_sc, y_oh, transientTime=0, verbose=1)

# 骨格＋音声の加重平均による最終精度確認 (例: 音声0.8, 骨格0.2)
all_pred = []
for i in range(len(y)):
    final_m_b.resetState(); final_m_a.resetState()
    p_b = np.mean(final_m_b.out_activation(np.dot(final_m_b._WOut, final_m_b.propagate(X_b_sc[i], verbose=0)).T), axis=0)
    p_a = np.mean(final_m_a.out_activation(np.dot(final_m_a._WOut, final_m_a.propagate(X_a_sc[i], verbose=0)).T), axis=0)
    all_pred.append(np.argmax(p_a * 0.8 + p_b * 0.2))

plt.figure(figsize=(10, 8), dpi=300)
cm = confusion_matrix(y, all_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CATEGORIES, yticklabels=CATEGORIES)
plt.title("Multimodal Fusion Confusion Matrix")
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"))

# ==========================================
# 6. 保存 (main.py と完全互換)
# ==========================================
model_pack = {
    "WOut_b": final_m_b._WOut,
    "WOut_a": final_m_a._WOut,
    "scalers": {
        "body": sc_b,
        "sound": sc_a
    },
    "params": {
        "body": {"res": best_b['res'], "lr": best_b['lr']},
        "sound": {"res": best_a['res'], "lr": best_a['lr']}
    },
    "class_names": CATEGORIES,
    "master_template": m_b,
    "L_MAX": L_MAX,
    "window_size": WINDOW_SIZE
}

with open("./model/multimodal_final_v2.pkl", "wb") as f:
    pickle.dump(model_pack, f)

print(f"\n✨ 全工程完了！'multimodal_final_v2.pkl' を保存しました。")