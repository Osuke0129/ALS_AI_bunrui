import os
import cv2
import numpy as np
import pickle
import pandas as pd
import whisper
import matplotlib.pyplot as plt
from math import atan2, degrees
from ultralytics import YOLO
from easyesn.PredictionESN import PredictionESN

# --- 1. 環境設定 ---
# 解析対象のディレクトリと既存モデルのパス
DATA_DIR = r"C:\Users\admin\yolov11_sample-main\yolov11_sample-main\input_data\yoshida"
MODEL_PKL = r"C:\Users\admin\ai_study\easyesn\model\multimodal_final_v2.pkl" 
RESULT_DIR = r"C:\Users\admin\ai_study\easyesn\result_output"
os.makedirs(RESULT_DIR, exist_ok=True)

# 推論パラメータ
FPS = 25
CONF_THRESHOLD = 0.5
ALPHA = 0.5        # 音声と骨格の統合比率 (0.5 = 50:50)
DECAY_RATE = 0.98  # 音声パルスの減衰率
WINDOW_SIZE = 100  # 4秒分のウィンドウ
STEP_SIZE = 50     # 2秒ずつのスライド

# --- 2. 補助関数 ---

def softmax(x):
    """数値を0-1の確率分布に変換する (合計が1.0になる)"""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

def get_robust_features(kraw, last_kpts=None, last_features=None, kp_index=None):
    """robasuto.pyの仕様に基づき14次元のロバスト特徴量を抽出する"""
    kpts = kraw.copy()
    kpts[kpts[:, 2] < CONF_THRESHOLD] = np.nan
    
    # 肩(5,6)と腰(11,12)の中点を算出
    s_mid = np.nanmean([kpts[5, :2], kpts[6, :2]], axis=0) if not np.isnan([kpts[5, :2], kpts[6, :2]]).all() else np.array([np.nan, np.nan])
    h_mid = np.nanmean([kpts[11, :2], kpts[12, :2]], axis=0) if not np.isnan([kpts[11, :2], kpts[12, :2]]).all() else np.array([np.nan, np.nan])
    
    # 胴体の長さを正規化基準とする
    torso_len = np.linalg.norm(s_mid - h_mid) if not np.isnan(s_mid).any() and not np.isnan(h_mid).any() else 1.0
    if torso_len < 0.01: torso_len = 1.0

    def ang(a, b, c):
        A, B, C = kpts[kp_index[a], :2], kpts[kp_index[b], :2], kpts[kp_index[c], :2]
        if np.isnan([A, B, C]).any(): return 0.0
        v1, v2 = A-B, C-B
        return abs(degrees(atan2(v1[0]*v2[1]-v1[1]*v2[0], v1[0]*v2[0]+v1[1]*v2[1])))

    def d_n(p, ref):
        if np.isnan(p).any() or np.isnan(ref).any(): return 0.0
        return np.linalg.norm(p - ref) / torso_len

    head_ref = kpts[0, :2] if not np.isnan(kpts[0, 0]) else s_mid
    
    # 特徴量生成 (12次元)
    current_raw = [
        ang('shoulder_l', 'elbow_l', 'wrist_l'), ang('shoulder_r', 'elbow_r', 'wrist_r'),
        abs(degrees(atan2(h_mid[1]-s_mid[1], h_mid[0]-s_mid[0])) - 90) if not np.isnan(s_mid).any() else 0.0,
        ang('hip_l', 'knee_l', 'ankle_l'), ang('hip_r', 'knee_r', 'ankle_r'),
        d_n(kpts[9, :2], head_ref), d_n(kpts[10, :2], head_ref),
        d_n(kpts[9, :2], h_mid), d_n(kpts[10, :2], h_mid),
        d_n(kpts[9, :2], kpts[5, :2]), d_n(kpts[10, :2], kpts[6, :2]),
        d_n(kpts[15, :2], kpts[16, :2])
    ]
    
    # 手首の速度(2次元)を追加し計14次元
    vel = [0.0, 0.0]
    if last_kpts is not None:
        for i, idx in enumerate([9, 10]):
            v = np.linalg.norm(kpts[idx, :2] - last_kpts[idx, :2])
            vel[i] = v / torso_len if not np.isnan(v) else 0.0
    current_raw += vel
    
    # 欠損値補完
    final_out = [v if v != 0.0 else (last_features[i] if last_features else 0.0) for i, v in enumerate(current_raw)]
    return final_out, kpts

def get_det_map(path, yolo_model):
    """介助者を特定する (最長出現 かつ 肩の位置が高い)"""
    print(f"🎬 動画読み込み中: {os.path.basename(path)}")
    cap = cv2.VideoCapture(path); stats = {}; f_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        res = yolo_model.track(frame, persist=True, verbose=False)[0]
        if res.boxes.id is not None:
            ids, kpts = res.boxes.id.int().cpu().numpy(), res.keypoints.data.cpu().numpy()
            for i, tid in enumerate(ids):
                if tid not in stats: stats[tid] = {'f': [], 'k': [], 'c': 0, 'y_sum': 0}
                stats[tid]['f'].append(f_idx); stats[tid]['k'].append(kpts[i])
                stats[tid]['c'] += 1
                s_y = np.nanmean([kpts[i, 5, 1], kpts[i, 6, 1]])
                if not np.isnan(s_y): stats[tid]['y_sum'] += s_y
        f_idx += 1
    cap.release()
    
    if not stats: return {}
    max_c = max(d['c'] for d in stats.values())
    top_ids = [tid for tid, d in stats.items() if d['c'] >= max_c * 0.9]
    best_id = min(top_ids, key=lambda tid: stats[tid]['y_sum'] / stats[tid]['c'])
    print(f"✅ 介助者確定 ID: {best_id}")
    return dict(zip(stats[best_id]['f'], stats[best_id]['k']))

# --- 3. メイン解析ルーチン ---

def run_analysis(v0, v1, audio_file):
    print("🚀 未知データ解析パイプラインを開始します...")
    # モデルの読み込み
    with open(MODEL_PKL, "rb") as f: 
        m = pickle.load(f)
    
    yolo = YOLO("yolo11n-pose.pt")
    
    # 1. 介助者特定と骨格抽出
    map0 = get_det_map(os.path.join(DATA_DIR, v0), yolo)
    map1 = get_det_map(os.path.join(DATA_DIR, v1), yolo)
    common = sorted(list(set(map0.keys()) & set(map1.keys())))
    
    if not common:
        print("❌ 両方のカメラで介助者が映っているフレームが見つかりませんでした。")
        return

    # 2. 特徴量計算
    kp_idx = {n: i for i, n in enumerate(['nose', 'eye_l', 'eye_r', 'ear_l', 'ear_r', 'shoulder_l', 'shoulder_r', 'elbow_l', 'elbow_r', 'wrist_l', 'wrist_r', 'hip_l', 'hip_r', 'knee_l', 'knee_r', 'ankle_l', 'ankle_r'])}
    keywords = ["いく", "ひざ", "まくら", "両手", "今日", "倒す", "入れる", "向ける", "大変", "失礼", "担当", "挿入", "曲げる", "本日", "立てる", "置く", "背中"]
    
    feats, l0, l1, lf0, lf1 = [], None, None, None, None
    for f in common:
        f0, l0 = get_robust_features(map0[f], l0, lf0, kp_idx)
        f1, l1 = get_robust_features(map1[f], l1, lf1, kp_idx)
        lf0, lf1 = f0, f1
        feats.append([f0[0], f0[1], f0[2], f1[3], f1[4], f0[5], f0[6], f1[7], f1[8], f0[9], f0[10], f1[11], f0[12], f0[13]])
    
    X_body = m["scalers"]["body"].transform(pd.DataFrame(feats).ffill().bfill().values)

    # 3. 音声パルス生成
    print("🎙️ Whisper音声解析中...")
    wh_model = whisper.load_model("large-v3")
    audio_res = wh_model.transcribe(os.path.join(DATA_DIR, audio_file), language="ja")
    
    a_raw = np.zeros((len(common), len(keywords)))
    for seg in audio_res['segments']:
        for i, f_idx in enumerate(common):
            if seg['start'] <= f_idx / FPS <= seg['end']:
                for j, kw in enumerate(keywords):
                    if kw in seg['text']: a_raw[i, j] = 1.0
    
    a_pulsed = np.zeros_like(a_raw)
    for col in range(len(keywords)):
        v = 0
        for row in range(len(common)):
            if a_raw[row, col] > 0.5: v = 1.0
            a_pulsed[row, col] = v; v *= DECAY_RATE
    
    X_sound = m["scalers"]["sound"].transform(a_pulsed)

    # 4. ESN推論
    esn_b = PredictionESN(n_input=14, n_reservoir=600, n_output=4, leakingRate=m['params']['body']['lr'])
    esn_a = PredictionESN(n_input=17, n_reservoir=600, n_output=4, leakingRate=m['params']['sound']['lr'])
    esn_b._WOut, esn_a._WOut = m["WOut_b"], m["WOut_a"]

    sliding_results = []
    print("🧠 スライドウィンドウ推論を実行中...")
    
    for start in range(0, len(common) - WINDOW_SIZE, STEP_SIZE):
        esn_b.resetState(); esn_a.resetState()
        win_probs = []
        for i in range(WINDOW_SIZE):
            idx = start + i
            
            # 内部状態を更新
            # sb, sa はモデルが期待する拡張ベクトル (状態+入力+バイアス) を返す
            sb = esn_b.propagate(X_body[idx:idx+1], verbose=0)
            sa = esn_a.propagate(X_sound[idx:idx+1], verbose=0)
            
            # flatten() を使うことで、形状が (1, 615) であっても (615,) になり
            # 重み行列 (4, 615) との dot 積が数学的に正しく実行されます
            out_b = np.dot(esn_b._WOut, sb.flatten())
            out_a = np.dot(esn_a._WOut, sa.flatten())
            
            # 統合してSoftmaxで確率化 (出力は4つの要素を持つベクトル)
            combined = (out_b * (1 - ALPHA)) + (out_a * ALPHA)
            win_probs.append(softmax(combined))
        
        # 窓内の平均確率を算出し、結果リストに追加
        mp = np.mean(win_probs, axis=0)
        sliding_results.append({
            'time': common[start] / FPS, 
            'label': m['class_names'][np.argmax(mp)], 
            'probs': mp
        })

    # 5. 結果の保存とグラフ生成
    print("📝 解析ログと波形グラフを書き出し中...")
    df = pd.DataFrame([
        {'time': r['time'], 'label': r['label'], **dict(zip(m['class_names'], r['probs']))} 
        for r in sliding_results
    ])
    
    csv_path = os.path.join(RESULT_DIR, "analysis_log.csv")
    df.to_csv(csv_path, index=False)
    
    plt.figure(figsize=(12, 6), dpi=100)
    for name in m['class_names']:
        plt.plot(df['time'], df[name], label=name, lw=2.5)
    
    plt.title("Action Phase Probability Waveform", fontsize=14)
    plt.xlabel("Time (seconds)", fontsize=12); plt.ylabel("Probability", fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.6); plt.legend(loc='upper right')
    plt.ylim(-0.05, 1.05)
    
    graph_path = os.path.join(RESULT_DIR, "phase_waveform.png")
    plt.savefig(graph_path)
    
    print(f"✨ 工程完了！")
    print(f"📍 CSV: {csv_path}")
    print(f"📍 Graph: {graph_path}")

if __name__ == "__main__":
    # 解析実行 (yoshida フォルダ内の指定ファイル)
    run_analysis("yoshida5_173141_cam0.mp4", "yoshida5_173141_cam1.mp4", "recording.m4a")