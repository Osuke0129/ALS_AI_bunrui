import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import cv2
import csv
import numpy as np
import glob
import shutil
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
from math import atan2, degrees

# --- 1. パス・設定 ---
# 解析したい動画のパス
VIDEO_PATH = r"C:\Users\admin\ai_study\easyesn\test\training.mp4"
# 推論に使うための出力CSVパス
OUTPUT_CSV = r"C:\Users\admin\ai_study\easyesn\test\combined_input.csv"
# 検出のしきい値（シングルカメラでの安定性を考慮し0.3に設定）
CONF_THRESHOLD = 0.3 

# 重要：学習コード(train.py)の期待する14次元の順番に完全準拠
ROBUST_COLS = [
    'left_elbow_angle',      # 0: 左肘の角度
    'right_elbow_angle',     # 1: 右肘の角度
    'torso_tilt',            # 2: 体幹の傾き
    'dist_wrist_head_l',     # 3: 左手首と頭の距離
    'dist_wrist_head_r',     # 4: 右手首と頭の距離
    'dist_wrist_shoulder_l', # 5: 左手首と左肩の距離
    'dist_wrist_shoulder_r', # 6: 右手首と右肩の距離
    'vel_wrist_l',           # 7: 左手首の速度（学習コードでの動き判定に使用）
    'vel_wrist_r',           # 8: 右手首の速度（学習コードでの動き判定に使用）
    'left_knee_angle',       # 9: 左膝の角度
    'right_knee_angle',      # 10: 右膝の角度
    'dist_wrist_hip_l',      # 11: 左手首と左腰の距離
    'dist_wrist_hip_r',      # 12: 右手首と右腰の距離
    'dist_ankle_ankle'       # 13: 両足首の距離
]

# YOLO Poseが定義する17箇所のキーポイント名
KEYPOINTS_NAME = [
    'nose', 'eye_l', 'eye_r', 'ear_l', 'ear_r', 
    'shoulder_l', 'shoulder_r', 'elbow_l', 'elbow_r', 
    'wrist_l', 'wrist_r', 'hip_l', 'hip_r', 'knee_l', 
    'knee_r', 'ankle_l', 'ankle_r'
]

# --- 2. 演算ロジック ---

def get_robust_features(kraw, last_kpts=None):
    """
    1フレームのキーポイントデータから、正規化された14次元の特徴量を抽出する。
    """
    KP_INDEX = {name: i for i, name in enumerate(KEYPOINTS_NAME)}
    kpts = kraw.copy()
    # 信頼度が低いポイントはNaNにして計算から除外
    kpts[kpts[:, 2] < CONF_THRESHOLD] = np.nan

    # 基準座標の取得
    s_l, s_r = kpts[KP_INDEX['shoulder_l'], :2], kpts[KP_INDEX['shoulder_r'], :2]
    h_l, h_r = kpts[KP_INDEX['hip_l'], :2], kpts[KP_INDEX['hip_r'], :2]
    
    # 肩の中点と腰の中点を算出（体幹の基準）
    s_mid = np.nanmean([s_l, s_r], axis=0) if not np.isnan([s_l, s_r]).all() else np.array([np.nan, np.nan])
    h_mid = np.nanmean([h_l, h_r], axis=0) if not np.isnan([h_l, h_r]).all() else np.array([np.nan, np.nan])
    
    # 体幹の長さを基準単位（1.0）として距離を正規化（カメラとの距離差を吸収）
    torso_len = np.linalg.norm(s_mid - h_mid) if not np.isnan(s_mid).any() and not np.isnan(h_mid).any() else 1.0
    if torso_len < 0.01: torso_len = 1.0

    def ang(a, b, c):
        """3点の名前から角度を算出"""
        A, B, C = kpts[KP_INDEX[a], :2], kpts[KP_INDEX[b], :2], kpts[KP_INDEX[c], :2]
        if np.isnan([A, B, C]).any(): return 0.0
        v1, v2 = A-B, C-B
        return abs(degrees(atan2(v1[0]*v2[1]-v1[1]*v2[0], v1[0]*v2[0]+v1[1]*v2[1])))

    def d_norm(p1, ref):
        """2点間の距離を体幹長で割って正規化"""
        if np.isnan(p1).any() or np.isnan(ref).any(): return 0.0
        return np.linalg.norm(p1 - ref) / torso_len

    # 特徴量リストの構築（並び順を厳守）
    head_ref = kpts[KP_INDEX['nose'], :2] if not np.isnan(kpts[KP_INDEX['nose'], 0]) else s_mid
    
    # 0-6: 角度と主要な距離
    feat = [
        ang('shoulder_l', 'elbow_l', 'wrist_l'),           # 0
        ang('shoulder_r', 'elbow_r', 'wrist_r'),           # 1
        abs(degrees(atan2(h_mid[1]-s_mid[1], h_mid[0]-s_mid[0])) - 90) if not np.isnan(s_mid).any() else 0.0, # 2
        d_norm(kpts[KP_INDEX['wrist_l'], :2], head_ref),   # 3
        d_norm(kpts[KP_INDEX['wrist_r'], :2], head_ref),   # 4
        d_norm(kpts[KP_INDEX['wrist_l'], :2], s_l),        # 5
        d_norm(kpts[KP_INDEX['wrist_r'], :2], s_r),        # 6
    ]

    # 7-8: 手首の移動速度（正規化済み）
    vel = [0.0, 0.0]
    if last_kpts is not None:
        for i, side in enumerate(['wrist_l', 'wrist_r']):
            if not np.isnan(kpts[KP_INDEX[side], 0]) and not np.isnan(last_kpts[KP_INDEX[side], 0]):
                v = np.linalg.norm(kpts[KP_INDEX[side], :2] - last_kpts[KP_INDEX[side], :2])
                vel[i] = v / torso_len
    feat.extend(vel)

    # 9-13: 膝の角度と腰周りの距離
    feat.extend([
        ang('hip_l', 'knee_l', 'ankle_l'),                 # 9
        ang('hip_r', 'knee_r', 'ankle_r'),                 # 10
        d_norm(kpts[KP_INDEX['wrist_l'], :2], h_mid),      # 11
        d_norm(kpts[KP_INDEX['wrist_r'], :2], h_mid),      # 12
        d_norm(kpts[KP_INDEX['ankle_l'], :2], kpts[KP_INDEX['ankle_r'], :2]) # 13
    ])
    
    return feat, kpts

# --- 3. メイン実行プロセス ---

def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ 動画ファイルが見つかりません: {VIDEO_PATH}")
        return

    print(f"🎬 解析開始: {os.path.basename(VIDEO_PATH)}")
    model = YOLO("yolo11n-pose.pt")
    cap = cv2.VideoCapture(VIDEO_PATH)
    
    # IDごとの統計情報（介助者特定用）
    id_stats = {} 
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # ByteTrackを用いて人物をトラッキング
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
        
        if results.boxes.id is not None:
            ids = results.boxes.id.int().cpu().numpy()
            kpts_raw = results.keypoints.data.cpu().numpy()
            
            for tid, kraw in zip(ids, kpts_raw):
                if tid not in id_stats:
                    id_stats[tid] = {
                        'data': [], 
                        'y_list': [], 
                        'last_kpts': None, 
                        'count': 0
                    }
                
                # 特徴量抽出
                features, current_kpts = get_robust_features(kraw, id_stats[tid]['last_kpts'])
                
                # 肩の高さを記録（介助者判定用：画面上部にいるほどY座標が小さい）
                s_mid_y = np.nanmean([kraw[5, 1], kraw[6, 1]]) if kraw[5, 2] > 0.3 or kraw[6, 2] > 0.3 else np.nan
                if not np.isnan(s_mid_y):
                    id_stats[tid]['y_list'].append(s_mid_y)
                
                id_stats[tid]['data'].append(features)
                id_stats[tid]['last_kpts'] = current_kpts
                id_stats[tid]['count'] += 1
        
        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  Progress: {frame_idx} frames processed...")

    cap.release()

    if not id_stats:
        print("❌ 人物が一人も検出されませんでした。")
        return

    # --- 介助者の特定ロジック ---
    # 1. 最も長く映っていたフレーム数を確認
    max_duration = max(info['count'] for info in id_stats.values())
    
    # 2. 8割以上出現している人の中から、平均的な肩の位置が最も高い（Yが最小）人を選択
    candidates = {tid: np.mean(info['y_list']) for tid, info in id_stats.items() 
                  if info['count'] > max_duration * 0.8 and info['y_list']}
    
    if candidates:
        best_id = min(candidates, key=candidates.get)
        print(f"👤 介助者を特定しました (ID:{best_id}, 平均肩高Y:{candidates[best_id]:.1f})")
    else:
        # 候補が絞れない場合は純粋に出現時間で判定
        best_id = max(id_stats, key=lambda k: id_stats[k]['count'])
        print(f"👤 条件に合う候補がいないため、最長出現IDを採用しました (ID:{best_id})")

    # CSVデータの作成
    df = pd.DataFrame(id_stats[best_id]['data'], columns=ROBUST_COLS)
    
    # 5フレーム移動平均による平滑化（震えやノイズの除去）
    df = df.rolling(window=5, min_periods=1, center=True).mean().fillna(0)
    
    # 保存（推論コードが読み込める形式）
    df.to_csv(OUTPUT_CSV, index=False)
    
    print("\n" + "="*40)
    print(f"✨ 骨格抽出が正常に完了しました！")
    print(f"📊 フレーム数: {len(df)}")
    print(f"📁 出力先: {OUTPUT_CSV}")
    print("="*40)

if __name__ == "__main__":
    main()