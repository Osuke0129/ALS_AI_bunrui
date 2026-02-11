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
# 0. 前処理関数（パルス開始点アライメント）
# ==========================================

def trim_to_peak_start(df, n_audio=17):
    """
    音声パルスが最大（1）になる位置を特定し、そこを先頭にする。
    値がすべて0の場合はNoneを返す。
    """
    # 音声データ列（14列目〜14+17列目）を数値として抽出
    audio_cols = df.iloc[:, 14:14+n_audio].apply(pd.to_numeric, errors='coerce').fillna(0).values
    
    # 全次元の中での絶対値の最大値を探す（パルスが立った瞬間）
    row_abs_max = np.max(np.abs(audio_cols), axis=1)
    
    if np.all(row_abs_max == 0):
        return None

    peak_idx = np.argmax(row_abs_max)
    
    # 最大値（パルス発生点）から最後までを切り出す
    trimmed_df = df.iloc[peak_idx:].reset_index(drop=True)
    return trimmed_df

# ==========================================
# 1. データロード & DTW同期（無音除外ロジック付き）
# ==========================================

N_AUDIO = 17  # 音声特徴量の次元数

def load_and_sync_all(root_dir="./training_data"):
    """
    全データをスキャンし、無音を除外。最長データ(L_MAX)をマスターとしてDTW同期を行う。
    """
    temp_data_list = []
    categories = {"chest": 0, "knees": 1, "change of position": 2, "pillow": 3}
    
    max_len = 0
    master_template = None

    print("🔍 ステップ1: 各データのパルス位置を確認し、完全無音データを除外しています...")
    
    for cat_name, label in categories.items():
        cat_path = os.path.join(root_dir, cat_name)
        if not os.path.exists(cat_path):
            print(f"⚠️ フォルダが見つかりません: {cat_path}")
            continue
        
        for t_dir in os.listdir(cat_path):
            csv_path = os.path.join(cat_path, t_dir, "combined_input.csv")
            if os.path.exists(csv_path):
                raw_df = pd.read_csv(csv_path)
                
                # パルス開始点でトリミング（内部で全0チェック実施）
                active_df = trim_to_peak_start(raw_df, n_audio=N_AUDIO)
                
                if active_df is None:
                    print(f"🚫 スキップ (完全無音): {cat_name}/{t_dir}")
                    continue
                
                # 数値データ化
                data = active_df.iloc[:, 14:14+N_AUDIO].apply(pd.to_numeric, errors='coerce').interpolate().fillna(0).values.astype(np.float32)
                
                temp_data_list.append((data, label))
                
                # 最長データの更新
                if len(data) > max_len:
                    max_len = len(data)
                    master_template = data

    if master_template is None:
        raise ValueError("❌ 有効な学習用データが見つかりませんでした。パスやファイル内容を確認してください。")
    
    L_MAX = max_len
    X_list, y_list = [], []
    
    print(f"📊 ステップ2: DTW同期を実行中 (有効サンプル数: {len(temp_data_list)}, 基準長: {L_MAX})...")

    for target_data, label in temp_data_list:
        # DTWで時間軸の対応付けを計算
        _, path = fastdtw(master_template, target_data, dist=euclidean)
        
        aligned = np.zeros((L_MAX, N_AUDIO), dtype=np.float32)
        counts = np.zeros(L_MAX)
        
        for m_idx, t_idx in path:
            aligned[m_idx] += target_data[t_idx]
            counts[m_idx] += 1
        
        for j in range(L_MAX):
            if counts[j] > 0:
                aligned[j] /= counts[j]
            else:
                aligned[j] = aligned[j-1] if j > 0 else target_data[0]
        
        X_list.append(aligned)
        y_list.append(label)
                
    return np.array(X_list), np.array(y_list), L_MAX, list(categories.keys())

# データ準備実行
X_raw, y, L_MAX, class_names = load_and_sync_all()
N_INPUT = X_raw.shape[2]

# 標準化
sc = StandardScaler()
X_sc = sc.fit_transform(X_raw.reshape(-1, N_INPUT)).reshape(X_raw.shape).astype(np.float32)

# One-hotラベル作成
y_oh = np.zeros((len(y), L_MAX, 4), dtype=np.float32)
for i, l in enumerate(y): 
    y_oh[i, :, l] = 1.0

# ==========================================
# 2. Optuna ハイパーパラメータ最適化（5-Fold CV）
# ==========================================
def objective(trial):
    lr = trial.suggest_float("leakingRate", 0.05, 0.9)
    res = trial.suggest_int("n_reservoir", 500, 1500, step=100)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_accuracies = []

    for train_idx, val_idx in skf.split(np.arange(len(y)), y):
        model = PredictionESN(n_input=N_INPUT, n_reservoir=res, n_output=4, leakingRate=lr)
        model.fit(X_sc[train_idx], y_oh[train_idx], transientTime=0, verbose=0)

        preds = []
        for i in val_idx:
            model.resetState()
            states = model.propagate(X_sc[i], verbose=0)
            out = model.out_activation(np.dot(model._WOut, states).T)
            preds.append(np.argmax(np.mean(out, axis=0)))
        
        fold_accuracies.append(accuracy_score(y[val_idx], preds))
    
    return np.mean(fold_accuracies)

print("\n🚀 ステップ3: パラメータ最適化を開始します...")
study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=15)
best = study.best_params

# ==========================================
# 3. 最終評価 & 結果保存（10-Fold CV）
# ==========================================
print("\n📊 ステップ4: 最終的な交差検証(10-Fold CV)を行っています...")
output_dir = "./model/results_sound_pulse"
os.makedirs(output_dir, exist_ok=True)

skf_final = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
all_y_true, all_y_pred = [], []

for fold, (train_idx, val_idx) in enumerate(skf_final.split(np.arange(len(y)), y)):
    final_m = PredictionESN(n_input=N_INPUT, n_reservoir=best['n_reservoir'], n_output=4, leakingRate=best['leakingRate'])
    final_m.fit(X_sc[train_idx], y_oh[train_idx], transientTime=0, verbose=0)
    
    for i in val_idx:
        final_m.resetState()
        states = final_m.propagate(X_sc[i], verbose=0)
        out = final_m.out_activation(np.dot(final_m._WOut, states).T)
        all_y_pred.append(np.argmax(np.mean(out, axis=0)))
        all_y_true.append(y[i])

# レポート作成と保存
report_str = classification_report(all_y_true, all_y_pred, target_names=class_names)
print("\n✨ 最終検証結果:\n", report_str)

with open(os.path.join(output_dir, "classification_report.txt"), "w") as f:
    f.write(f"Best Params: {best}\nL_MAX: {L_MAX}\n\n{report_str}")

# 混同行列の画像保存
plt.figure(figsize=(10, 8), dpi=200)
cm = confusion_matrix(all_y_true, all_y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=class_names, yticklabels=class_names)
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title("Confusion Matrix: Sound Pulse Recognition (Zero-Excluded)")
plt.savefig(os.path.join(output_dir, "sound_confusion_matrix.png"))

# 最終モデルを全データで保存
final_model_full = PredictionESN(n_input=N_INPUT, n_reservoir=best['n_reservoir'], n_output=4, leakingRate=best['leakingRate'])
final_model_full.fit(X_sc, y_oh, transientTime=0, verbose=1)

with open("./model/sound_pulse_final_model.pkl", "wb") as f:
    pickle.dump({
        "WOut": final_model_full._WOut, 
        "scaler": sc, 
        "best_params": best, 
        "class_names": class_names, 
        "L_MAX": L_MAX
    }, f)

print(f"\n✅ 完了！無音を除去した {len(y)} 件のデータで学習しました。")