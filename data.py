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
# 0. 前処理関数
# ==========================================

def trim_to_active_segment(df, padding=15):
    """動きがある区間のみを切り出す（骨格データ 0-13列目を使用）"""
    movement_active = (df.iloc[:, 7] + df.iloc[:, 8]) > 0.02
    active_indices = movement_active[movement_active].index
    if len(active_indices) == 0: return df
    start_idx = max(0, active_indices[0] - padding)
    end_idx = min(len(df), active_indices[-1] + padding)
    return df.iloc[start_idx:end_idx+1].reset_index(drop=True)

def softmax(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)

# ==========================================
# 1. データロード & DTW同期
# ==========================================

def find_master_template(root_dir):
    max_len = 0
    master_data = None
    categories = ["chest", "knees", "change of position", "pillow"]
    for cat in categories:
        cat_path = os.path.join(root_dir, cat)
        if not os.path.exists(cat_path): continue
        for t_dir in os.listdir(cat_path):
            csv_path = os.path.join(cat_path, t_dir, "combined_input.csv")
            if os.path.exists(csv_path):
                raw_df = pd.read_csv(csv_path)
                trimmed_df = trim_to_active_segment(raw_df)
                data = trimmed_df.iloc[:, :14].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32)
                if len(data) > max_len:
                    max_len = len(data)
                    master_data = data
    return master_data, max_len

def load_and_sync_all(root_dir="./training_data"):
    master_template, L_MAX = find_master_template(root_dir)
    if master_template is None: raise ValueError("学習データが見つかりません。")

    N_BODY = 14
    X_list, y_list = [], []
    categories = {"chest": 0, "knees": 1, "change of position": 2, "pillow": 3}
    
    print(f"📊 DTW同期を開始 (骨格のみ / 基準長: {L_MAX})...")
    for cat_name, label in categories.items():
        cat_path = os.path.join(root_dir, cat_name)
        if not os.path.exists(cat_path): continue
        print(f"📂 カテゴリ: {cat_name.upper()} を処理中...")
        for t_dir in os.listdir(cat_path):
            csv_path = os.path.join(cat_path, t_dir, "combined_input.csv")
            if os.path.exists(csv_path):
                raw_df = pd.read_csv(csv_path)
                active_df = trim_to_active_segment(raw_df)
                target_data = active_df.iloc[:, :N_BODY].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32)
                
                _, path = fastdtw(master_template, target_data, dist=euclidean)
                
                aligned = np.zeros((L_MAX, N_BODY), dtype=np.float32)
                counts = np.zeros(L_MAX)
                for m_idx, t_idx in path:
                    aligned[m_idx] += target_data[t_idx]; counts[m_idx] += 1
                for j in range(L_MAX):
                    if counts[j] > 0: aligned[j] /= counts[j]
                    else: aligned[j] = aligned[j-1] if j > 0 else target_data[0]
                
                X_list.append(aligned)
                y_list.append(label)
                
    return np.array(X_list), np.array(y_list), L_MAX, list(categories.keys())

X_raw, y, L_MAX, class_names = load_and_sync_all()
N_INPUT = X_raw.shape[2] 
sc = StandardScaler()
X_sc = sc.fit_transform(X_raw.reshape(-1, N_INPUT)).reshape(X_raw.shape).astype(np.float32)
y_oh = np.zeros((len(y), L_MAX, 4), dtype=np.float32)
for i, l in enumerate(y): y_oh[i, :, l] = 1.0

# ==========================================
# 2. Optuna 最適化
# ==========================================
def objective(trial):
    lr = trial.suggest_float("leakingRate", 0.1, 0.9)
    res = trial.suggest_int("n_reservoir", 500, 1500, step=100)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    fold_accuracies = []

    for train_idx, val_idx in skf.split(np.arange(len(y)), y):
        model = PredictionESN(n_input=N_INPUT, n_reservoir=res, n_output=4, leakingRate=lr)
        model.fit(X_sc[train_idx], y_oh[train_idx], transientTime=0, verbose=0)

        preds = []
        for i in val_idx:
            # 修正ポイント: propagate と WOut を使用した推論
            model.resetState()
            states = model.propagate(X_sc[i], verbose=0)
            out = model.out_activation(np.dot(model._WOut, states).T)
            preds.append(np.argmax(np.mean(out, axis=0)))
        
        fold_accuracies.append(accuracy_score(y[val_idx], preds))
    return np.mean(fold_accuracies)

print("\n🚀 パラメータ最適化中 (骨格モデル)...")
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=15)
best = study.best_params

# ==========================================
# 3. 論文用：最終交差検証と結果の保存
# ==========================================
print("\n📊 論文用最終統計の計算中 (10-Fold CV)...")
output_dir = "./model/results_body_only"
os.makedirs(output_dir, exist_ok=True)

skf_final = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
all_y_true = []
all_y_pred = []
fold_scores = []

for fold, (train_idx, val_idx) in enumerate(skf_final.split(np.arange(len(y)), y)):
    final_m = PredictionESN(n_input=N_INPUT, n_reservoir=best['n_reservoir'], n_output=4, leakingRate=best['leakingRate'])
    final_m.fit(X_sc[train_idx], y_oh[train_idx], transientTime=0, verbose=0)
    
    fold_preds = []
    for i in val_idx:
        final_m.resetState()
        states = final_m.propagate(X_sc[i], verbose=0)
        out = final_m.out_activation(np.dot(final_m._WOut, states).T)
        fold_preds.append(np.argmax(np.mean(out, axis=0)))
    
    acc = accuracy_score(y[val_idx], fold_preds)
    fold_scores.append(acc)
    all_y_true.extend(y[val_idx])
    all_y_pred.extend(fold_preds)
    print(f" Fold {fold+1} Accuracy: {acc:.4f}")

# レポート保存
with open(os.path.join(output_dir, "classification_summary.txt"), "w") as f:
    f.write(f"Best Parameters: {best}\n")
    f.write(f"Mean Accuracy: {np.mean(fold_scores):.4f} (+/- {np.std(fold_scores):.4f})\n\n")
    f.write(classification_report(all_y_true, all_y_pred, target_names=class_names))

# 混同行列保存
plt.figure(figsize=(10, 8), dpi=300)
cm = confusion_matrix(all_y_true, all_y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)
plt.title("Confusion Matrix: Body-only ESN")
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
plt.savefig(os.path.join(output_dir, "confusion_matrix.pdf"))

# 最終モデル保存
final_model_full = PredictionESN(n_input=N_INPUT, n_reservoir=best['n_reservoir'], n_output=4, leakingRate=best['leakingRate'])
final_model_full.fit(X_sc, y_oh, transientTime=0, verbose=1)

with open("./model/body_only_model.pkl", "wb") as f:
    pickle.dump({"WOut": final_model_full._WOut, "scaler": sc, "best_params": best, "class_names": class_names, "L_MAX": L_MAX}, f)

print(f"\n✅ 完了！結果は {output_dir} を確認してください。")