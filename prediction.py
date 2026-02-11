import os
import cv2
import numpy as np
import pickle
import pandas as pd
import whisper
import torch
import librosa
import unicodedata
import matplotlib.pyplot as plt
from math import sqrt, atan2, degrees
from ultralytics import YOLO
from easyesn.PredictionESN import PredictionESN

# ==========================================
# 1. 環境設定・定数
# ==========================================
DATA_DIR = r"C:\Users\admin\yolov11_sample-main\yolov11_sample-main\input_data\yoshida"
MODEL_PKL = r"C:\Users\admin\ai_study\easyesn\model\ultimate_hybrid_full2.pkl"
YOLO_WEIGHTS = "yolo11n-pose.pt"
RESULT_DIR = r"C:\Users\admin\ai_study\easyesn\result_output"
os.makedirs(RESULT_DIR, exist_ok=True)

FPS = 25
CLASS_NAMES = ["chest", "knees", "change of position", "pillow"]
KEYWORDS = [
    "担当", "本日", "今日", "乗せる", "たつみ", "立てる", "曲げる", "立たす", 
    "明日", "たてる", "変化", "横向き", "向き", "抜ける", "変換", "まくら", 
    "せなか", "後ろ", "挿入", "マクラス"
]

# --- 補助関数 ---
def dist_n(p1, p2):
    return sqrt((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2)

def get_angle(p1, p2, p3):
    v1 = np.array([p1[0]-p2[0], p1[1]-p2[1]])
    v2 = np.array([p3[0]-p2[0], p3[1]-p2[1]])
    dot = np.dot(v1, v2); cross = v1[0]*v2[1] - v1[1]*v2[0]
    return abs(degrees(atan2(cross, dot)))

def normalize_text(text):
    text = unicodedata.normalize('NFKC', text)
    mapping = {
        "枕": "まくら", "マクラ": "まくら", "膝": "ひざ", "ヒザ": "ひざ", 
        "背中": "せなか", "身体": "からだ", "側臥位": "横向き", "体位変換": "変換"
    }
    for k, v in mapping.items():
        text = text.replace(k, v)
    return text

def find_clap_time_from_wave(audio_path):
    try:
        y, sr = librosa.load(audio_path)
        onset_frames = librosa.onset.onset_detect(y=y, sr=sr, backtrack=True)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr)
        if len(onset_times) == 0: return 0.0
        first_5s = [t for t in onset_times if t < 5.0]
        amplitudes = [np.max(np.abs(y[int(t*sr):int((t+0.1)*sr)])) for t in first_5s]
        return first_5s[np.argmax(amplitudes)] if first_5s else 0.0
    except: return 0.0

def apply_audio_pulse_consistent(audio_raw, decay_rate=0.92):
    pulsed_data = np.zeros_like(audio_raw)
    for col in range(audio_raw.shape[1]):
        current_val = 0
        for row in range(audio_raw.shape[0]):
            if audio_raw[row, col] > 0.5: current_val = 1.0
            pulsed_data[row, col] = current_val
            current_val *= decay_rate
            if current_val < 0.001: current_val = 0
    return pulsed_data

# ==========================================
# 2. メイン解析エンジン
# ==========================================
def run_full_analysis(cam0_name, cam1_name, audio_name):
    path0 = os.path.normpath(os.path.join(DATA_DIR, cam0_name))
    path1 = os.path.normpath(os.path.join(DATA_DIR, cam1_name))
    path_a = os.path.normpath(os.path.join(DATA_DIR, audio_name))

    print(f"\n--- [開始] 改良ウェーブ解析プロセス ---")
    clap_t = find_clap_time_from_wave(path_a)
    print(f"⏱️ 同期基準点: {clap_t:.2f}秒")

    with open(MODEL_PKL, "rb") as f:
        m = pickle.load(f)

    # [STEP 1] 骨格解析
    model_yolo = YOLO(YOLO_WEIGHTS)
    cap0 = cv2.VideoCapture(path0); cap1 = cv2.VideoCapture(path1)
    start_frame = int(clap_t * FPS)
    total_f = min(int(cap0.get(cv2.CAP_PROP_FRAME_COUNT)) - start_frame, 
                  int(cap1.get(cv2.CAP_PROP_FRAME_COUNT)) - start_frame)
    
    cap0.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cap1.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    feat_14_list = []; prev_k0 = None
    print(f"🦴 [STEP 1] 骨格解析中... ({total_f} frames)")
    
    for i in range(total_f):
        ret0, f0 = cap0.read(); ret1, f1 = cap1.read()
        if not (ret0 and ret1): break
        res0 = model_yolo.track(f0, persist=True, verbose=False, conf=0.5)
        res1 = model_yolo.track(f1, persist=True, verbose=False, conf=0.5)
        
        if res0[0].boxes.id is not None and res1[0].boxes.id is not None:
            k0 = res0[0].keypoints.xyn[0].cpu().numpy()
            k1 = res1[0].keypoints.xyn[0].cpu().numpy()
            f14 = [
                get_angle(k0[5], k0[7], k0[9]), get_angle(k0[6], k0[8], k0[10]),
                degrees(atan2((k1[11,1]+k1[12,1])/2 - (k0[5,1]+k0[6,1])/2, (k1[11,0]+k1[12,0])/2 - (k0[5,0]+k0[6,0])/2))-90,
                dist_n(k0[9], k0[0]), dist_n(k0[10], k0[0]), dist_n(k0[9], k0[5]), dist_n(k0[10], k0[6]),
                dist_n(k0[9], prev_k0[9]) if prev_k0 is not None else 0,
                dist_n(k0[10], prev_k0[10]) if prev_k0 is not None else 0,
                get_angle(k1[11], k1[13], k1[15]), get_angle(k1[12], k1[14], k1[16]),
                dist_n(k0[9], k1[11]), dist_n(k0[10], k1[12]), dist_n(k1[15], k1[16])
            ]
            feat_14_list.append(f14); prev_k0 = k0
        else:
            feat_14_list.append(feat_14_list[-1] if len(feat_14_list) > 0 else [0.0]*14)
    cap0.release(); cap1.release()

    # [STEP 2] 音声解析
    print("🎙️ [STEP 2] 音声解析中...")
    model_wh = whisper.load_model("base")
    audio_res = model_wh.transcribe(path_a, language="ja", verbose=False)
    audio_raw = np.zeros((total_f, 20))
    
    for seg in audio_res['segments']:
        clean_text = normalize_text(seg['text'])
        sync_frame = int((seg['start'] - clap_t) * FPS)
        for idx, kw in enumerate(KEYWORDS):
            if kw in clean_text:
                if 0 <= sync_frame < total_f:
                    audio_raw[sync_frame, idx] = 1.0

    audio_pulsed = apply_audio_pulse_consistent(audio_raw)

    # [STEP 3] 推論 (Alpha強化・特徴量ブースト・シャープネス)
    print("🧠 [STEP 3] 統合推論中...")
    X_body_14 = np.array(feat_14_list)
    X_body_diff = np.diff(X_body_14, axis=0, prepend=X_body_14[0:1])
    X_body_28 = np.concatenate([X_body_14, X_body_diff], axis=1).astype(np.float32)
    
    X_body_sc = m["scaler_b"].transform(X_body_28)
    X_audio_sc = m["scaler_a"].transform(audio_pulsed)

    esn_b = PredictionESN(n_input=28, n_reservoir=m["best"]["res_body"], n_output=4)
    esn_a = PredictionESN(n_input=20, n_reservoir=800, n_output=4)
    esn_b._WOut, esn_a._WOut = m["WOut_b"], m["WOut_a"]

    final_probs_raw = []
    esn_b.resetState(); esn_a.resetState()
    
    # 🌟 改善1: 音声の重みを極大化 (Alpha = 0.8)
    alpha = 0.8 
    
    for i in range(total_f):
        out_b = esn_b.out_activation(np.dot(esn_b._WOut, esn_b.propagate(X_body_sc[i:i+1], verbose=0)).T)[0]
        out_a = esn_a.out_activation(np.dot(esn_a._WOut, esn_a.propagate(X_audio_sc[i:i+1], verbose=0)).T)[0]
        
        combined = (out_b * (1 - alpha)) + (out_a * alpha)
        
        # 🌟 改善2: 音声「せなか」検知中に change of position (2) を直接ブースト
        # v_せなか は KEYWORDS の 16番目
        if audio_pulsed[i, 16] > 0.1:
            combined[2] += (audio_pulsed[i, 16] * 2.5) 

        # 🌟 改善3: 体幹の傾き速度が大きい時に判定を補助
        tilt_vel = abs(X_body_diff[i, 2])
        if tilt_vel > 5.0:
            combined[2] += (tilt_vel * 0.1)

        # 🌟 改善4: Softmax温度調整 (3倍) で確率のキレを出す
        e_x = np.exp(combined * 3.0) 
        final_probs_raw.append(e_x / e_x.sum())
    
    # [STEP 4] 🌟 波形スムージング (移動平均)
    print("🌊 [STEP 4] 波形スムージング処理中...")
    df_probs = pd.DataFrame(final_probs_raw, columns=[f"prob_{name}" for name in CLASS_NAMES])
    
    # 前後1.6秒(40フレーム)の移動平均で「波」を作る
    window_size = 40
    df_smoothed = df_probs.rolling(window=window_size, center=True, min_periods=1).mean()
    
    # 再正規化 (合計を1.0に揃える)
    df_smoothed = df_smoothed.div(df_smoothed.sum(axis=1), axis=0)

    # [STEP 5] 保存とグラフ作成
    print("📊 [STEP 5] 保存中...")
    cols_body = ["left_elbow_angle", "right_elbow_angle", "torso_tilt", "dist_wrist_head_l", "dist_wrist_head_r", "dist_wrist_shoulder_l", "dist_wrist_shoulder_r", "vel_wrist_l", "vel_wrist_r", "left_knee_angle", "right_knee_angle", "dist_wrist_hip_l", "dist_wrist_hip_r", "dist_ankle_ankle"]
    cols_audio = [f"v_{kw}" for kw in KEYWORDS]
    
    df_final = pd.concat([
        pd.DataFrame(X_body_14, columns=cols_body),
        pd.DataFrame(audio_pulsed, columns=cols_audio),
        df_smoothed
    ], axis=1)
    
    csv_path = os.path.join(RESULT_DIR, "analysis_debug_result.csv")
    df_final.to_csv(csv_path, index=False)

    plt.figure(figsize=(12, 6))
    time_axis = np.arange(total_f) / FPS
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'] # chest, knees, change, pillow
    for i, name in enumerate(CLASS_NAMES):
        plt.plot(time_axis, df_smoothed[f"prob_{name}"], label=name, color=colors[i], linewidth=2.5)
    
    plt.title("Wave-Style Activity Recognition Probs (Alpha=0.8 + Smoothing)", fontsize=14)
    plt.xlabel("Time (s)"); plt.ylabel("Probability"); plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle=':', alpha=0.6); plt.legend(loc='upper right')
    plt.savefig(os.path.join(RESULT_DIR, "wave_peak_graph.png"))
    
    print(f"✅ すべての処理が完了しました。")
    print(f" - CSV: {csv_path}")
    print(f" - グラフ: {os.path.join(RESULT_DIR, 'wave_peak_graph.png')}")

if __name__ == "__main__":
    run_full_analysis("yoshida5_173141_cam0.mp4", "yoshida5_173141_cam1.mp4", "recording.m4a")