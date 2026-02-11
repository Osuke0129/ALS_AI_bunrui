import os
import cv2
import numpy as np
import pickle
import pandas as pd
import torch
import whisper
import matplotlib.pyplot as plt
from math import sqrt, atan2, degrees
from ultralytics import YOLO
from easyesn.PredictionESN import PredictionESN

# ==========================================
# 1. 環境設定・定数（あなたの環境に合わせて調整）
# ==========================================
MODEL_PKL = "./model/multimodal_final_v2.pkl"
YOLO_WEIGHTS = "yolo11n-pose.pt"
RESULT_DIR = "./result_output"
os.makedirs(RESULT_DIR, exist_ok=True)

FPS = 25
ALPHA_FIXED = 0.40         # 音声の重み（0.4）
ANOTHER_THRESHOLD = 0.5    # 棄却閾値（少し下げて反応を良くする）
WINDOW_SIZE = 30           # スムージング（約1.2秒）
HYS_WEIGHT = 0.12          # 粘り強さ
VEL_BOOST = 1.5            # 動きが激しい時の体位変換強化

CLASS_NAMES = ["chest", "knees", "change of position", "pillow"]
KEYWORDS = ["いく", "ひざ", "まくら", "両手", "今日", "倒す", "入れる", 
            "向ける", "大変", "失礼", "担当", "挿入", "曲げる", "本日", 
            "立てる", "置く", "背中"]

# ==========================================
# 2. 特徴量計算ロジック
# ==========================================
def get_body_features(kpts, prev_kpts, w, h):
    def ang(a, b, c):
        v1 = (kpts[a,0]-kpts[b,0], kpts[a,1]-kpts[b,1])
        v2 = (kpts[c,0]-kpts[b,0], kpts[c,1]-kpts[b,1])
        dot, cross = v1[0]*v2[0]+v1[1]*v2[1], v1[0]*v2[1]-v1[1]*v2[0]
        return abs(degrees(atan2(cross, dot)))
    norm = sqrt(w * h)
    def dist_n(p1, p2):
        return sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) / norm
    return [
        ang(5, 7, 9), ang(6, 8, 10), 
        abs(degrees(atan2((kpts[11,1]+kpts[12,1])/2 - (kpts[5,1]+kpts[6,1])/2, 
                          (kpts[11,0]+kpts[12,0])/2 - (kpts[5,0]+kpts[6,0])/2))-90),
        dist_n(kpts[9], kpts[0]), dist_n(kpts[10], kpts[0]),
        dist_n(kpts[9], kpts[5]), dist_n(kpts[10], kpts[6]),
        dist_n(kpts[9], prev_kpts[9]) if prev_kpts is not None else 0,
        dist_n(kpts[10], prev_kpts[10]) if prev_kpts is not None else 0,
        ang(11, 13, 15), ang(12, 14, 16),
        dist_n(kpts[9], kpts[11]), dist_n(kpts[10], kpts[12]),
        dist_n(kpts[15], kpts[16])
    ]

# ==========================================
# 3. 実行メイン
# ==========================================
def run_ultimate_system(video_path):
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    result_video = os.path.join(RESULT_DIR, f"result_{base_name}.mp4")
    
    with open(MODEL_PKL, "rb") as f:
        m = pickle.load(f)

    # --- Step 1: 解析 (YOLO & Whisper) ---
    print("🔍 [1/3] 動画解析中...")
    yolo = YOLO(YOLO_WEIGHTS)
    cap = cv2.VideoCapture(video_path)
    w, h, total_f = int(cap.get(3)), int(cap.get(4)), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    body_raw, prev_kpts = [], None
    for _ in range(total_f):
        ret, frame = cap.read()
        if not ret: break
        res = yolo.track(frame, persist=True, verbose=False)[0]
        if res.keypoints is not None and len(res.keypoints.data) > 0:
            kpts = res.keypoints.data.cpu().numpy()[0]
            body_raw.append(get_body_features(kpts, prev_kpts, w, h))
            prev_kpts = kpts
        else: body_raw.append([0]*14)
    cap.release()

    # 音声解析
    audio_flags = np.zeros((total_f, 17))
    stt = whisper.load_model("small").transcribe(video_path, language="ja")
    for seg in stt['segments']:
        f_start = int(seg['start'] * FPS)
        for i, word in enumerate(KEYWORDS):
            if word in seg['text']:
                if f_start < total_f: audio_flags[f_start, i] = 1.0

    # --- Step 2: 推論ロジック ---
    print("🧠 [2/3] リザバー推論 & 判定中...")
    X_body = m["scalers"]["body"].transform(np.array(body_raw))
    # 音声パルス化
    audio_data = np.zeros_like(audio_flags)
    for c in range(17):
        v = 0
        for r in range(total_f):
            if audio_flags[r, c] > 0.5: v = 1.0
            audio_data[r, c] = v
            v *= 0.9
    X_audio = m["scalers"]["sound"].transform(audio_data)

    esn_b = PredictionESN(n_input=14, n_reservoir=m["params"]["body"]["res"], n_output=4); esn_b._WOut = m["WOut_b"]
    esn_a = PredictionESN(n_input=17, n_reservoir=m["params"]["sound"]["res"], n_output=4); esn_a._WOut = m["WOut_a"]

    esn_b.resetState(); esn_a.resetState()
    # フレームごとの判定値を保持
    score_list = []
    for i in range(total_f):
        out_b = esn_b.out_activation(np.dot(esn_b._WOut, esn_b.propagate(X_body[i:i+1], verbose=0)).T)[0]
        out_a = esn_a.out_activation(np.dot(esn_a._WOut, esn_a.propagate(X_audio[i:i+1], verbose=0)).T)[0]
        
        # 統合
        combined = (out_b * (1 - ALPHA_FIXED)) + (out_a * ALPHA_FIXED)
        
        # 【再搭載】速度による体位変換ブースト (列7, 8 が速度)
        vel = body_raw[i][7] + body_raw[i][8]
        combined[2] *= (1.0 + vel * VEL_BOOST)
        score_list.append(combined)

    # スムージング
    df_scores = pd.DataFrame(score_list, columns=CLASS_NAMES)
    smooth_scores = df_scores.rolling(window=WINDOW_SIZE, min_periods=1).mean()

    # --- Step 3: 動画書き出し & ログ ---
    print("🎨 [3/3] 結果動画を作成中...")
    cap = cv2.VideoCapture(video_path)
    out_video = cv2.VideoWriter(result_video, cv2.VideoWriter_fourcc(*'mp4v'), FPS, (w, h))
    last_idx = -1
    
    for i in range(total_f):
        ret, frame = cap.read()
        if not ret: break
        
        probs = smooth_scores.iloc[i].values.copy()
        if last_idx != -1: probs[last_idx] += HYS_WEIGHT # ヒステリシス
        
        max_p = np.max(probs)
        current_idx = np.argmax(probs)
        label = CLASS_NAMES[current_idx].upper() if max_p >= ANOTHER_THRESHOLD else "ANOTHER"
        last_idx = current_idx if label != "ANOTHER" else -1

        # 動画に文字入れ
        color = (0, 255, 0) if label != "ANOTHER" else (0, 0, 255)
        cv2.putText(frame, f"ACTION: {label}", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
        cv2.putText(frame, f"CONF: {max_p:.2f}", (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        out_video.write(frame)
    
    cap.release(); out_video.release()
    print(f"✅ 完了！ 保存先: {result_video}")

if __name__ == "__main__":
    path = input("解析する動画のパス: ")
    run_ultimate_system(path)