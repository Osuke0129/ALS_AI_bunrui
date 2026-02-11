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

# --- 設定 ---
# 解析対象のディレクトリ
SPECIFIC_INPUT_DIR = r"C:\Users\admin\ai_study\easyesn\test"
PARENT_DIR = "training_data"
NORMALIZED_SUBDIR = "robust_features"
CONF_THRESHOLD = 0.5 

KEYPOINTS_NAME = [
    'nose', 'eye_l', 'eye_r', 'ear_l', 'ear_r', 
    'shoulder_l', 'shoulder_r', 'elbow_l', 'elbow_r', 
    'wrist_l', 'wrist_r', 'hip_l', 'hip_r', 'knee_l', 
    'knee_r', 'ankle_l', 'ankle_r'
]

ROBUST_COLS = [
    'left_elbow_angle', 'right_elbow_angle', 'torso_tilt', 'left_knee_angle', 'right_knee_angle',
    'dist_wrist_head_l', 'dist_wrist_head_r', 
    'dist_wrist_hip_l', 'dist_wrist_hip_r',
    'dist_wrist_shoulder_l', 'dist_wrist_shoulder_r',
    'dist_ankle_ankle',
    'vel_wrist_l', 'vel_wrist_r'
]

# --- 演算ロジック ---

def get_robust_features(kraw, last_kpts=None):
    KP_INDEX = {name: i for i, name in enumerate(KEYPOINTS_NAME)}
    kpts = kraw.copy()
    kpts[kpts[:, 2] < CONF_THRESHOLD] = np.nan

    # 体幹長による正規化（カメラ距離の違いを吸収）
    s_l, s_r = kpts[KP_INDEX['shoulder_l'], :2], kpts[KP_INDEX['shoulder_r'], :2]
    h_l, h_r = kpts[KP_INDEX['hip_l'], :2], kpts[KP_INDEX['hip_r'], :2]
    
    s_mid = np.nanmean([s_l, s_r], axis=0) if not np.isnan([s_l, s_r]).all() else np.array([np.nan, np.nan])
    h_mid = np.nanmean([h_l, h_r], axis=0) if not np.isnan([h_l, h_r]).all() else np.array([np.nan, np.nan])
    
    torso_len = np.linalg.norm(s_mid - h_mid) if not np.isnan(s_mid).any() and not np.isnan(h_mid).any() else 1.0
    if torso_len < 0.01: torso_len = 1.0

    def ang(a, b, c):
        A, B, C = kpts[KP_INDEX[a], :2], kpts[KP_INDEX[b], :2], kpts[KP_INDEX[c], :2]
        if np.isnan([A, B, C]).any(): return 0.0
        v1, v2 = A-B, C-B
        return abs(degrees(atan2(v1[0]*v2[1]-v1[1]*v2[0], v1[0]*v2[0]+v1[1]*v2[1])))

    angles = [
        ang('shoulder_l', 'elbow_l', 'wrist_l'),
        ang('shoulder_r', 'elbow_r', 'wrist_r'),
        abs(degrees(atan2(h_mid[1]-s_mid[1], h_mid[0]-s_mid[0])) - 90) if not np.isnan(s_mid).any() else 0.0,
        ang('hip_l', 'knee_l', 'ankle_l'),
        ang('hip_r', 'knee_r', 'ankle_r')
    ]

    head_ref = kpts[KP_INDEX['nose'], :2] if not np.isnan(kpts[KP_INDEX['nose'], 0]) else s_mid
    
    def d_norm(p1, ref):
        if np.isnan(p1).any() or np.isnan(ref).any(): return 0.0
        return np.linalg.norm(p1 - ref) / torso_len

    distances = [
        d_norm(kpts[KP_INDEX['wrist_l'], :2], head_ref),
        d_norm(kpts[KP_INDEX['wrist_r'], :2], head_ref),
        d_norm(kpts[KP_INDEX['wrist_l'], :2], h_mid),
        d_norm(kpts[KP_INDEX['wrist_r'], :2], h_mid),
        d_norm(kpts[KP_INDEX['wrist_l'], :2], s_l),
        d_norm(kpts[KP_INDEX['wrist_r'], :2], s_r),
        d_norm(kpts[KP_INDEX['ankle_l'], :2], kpts[KP_INDEX['ankle_r'], :2])
    ]

    vel = [0.0, 0.0]
    if last_kpts is not None:
        for i, side in enumerate(['wrist_l', 'wrist_r']):
            v = np.linalg.norm(kpts[KP_INDEX[side], :2] - last_kpts[KP_INDEX[side], :2])
            vel[i] = v / torso_len if not np.isnan(v) else 0.0

    return angles + distances + vel, kpts

def merge_cameras(trial_dir):
    """cam0(上半身)とcam1(下半身)のCSVを結合する"""
    trial_path = Path(trial_dir)
    path_u = trial_path / "upper" / NORMALIZED_SUBDIR / "main_person.csv"
    path_l = trial_path / "lower" / NORMALIZED_SUBDIR / "main_person.csv"

    if path_u.exists() and path_l.exists():
        df_u = pd.read_csv(path_u)
        df_l = pd.read_csv(path_l)
        min_len = min(len(df_u), len(df_l))
        df_u, df_l = df_u.iloc[:min_len], df_l.iloc[:min_len]

        u_cols = ['left_elbow_angle', 'right_elbow_angle', 'torso_tilt', 'dist_wrist_head_l', 
                  'dist_wrist_head_r', 'dist_wrist_shoulder_l', 'dist_wrist_shoulder_r', 'vel_wrist_l', 'vel_wrist_r']
        l_cols = ['left_knee_angle', 'right_knee_angle', 'dist_wrist_hip_l', 'dist_wrist_hip_r', 'dist_ankle_ankle']

        combined = pd.concat([df_u[u_cols], df_l[l_cols]], axis=1)
        # 5フレーム移動平均で平滑化
        combined = combined.rolling(window=5, min_periods=1, center=True).mean().fillna(0)
        
        out_path = trial_path / "combined_input.csv"
        combined.to_csv(out_path, index=False)
        print(f"✅ [Merge Success] {out_path}")

# --- メイン処理 ---

def main():
    model = YOLO("yolo11n-pose.pt")
    # yoshidaフォルダ内のmp4を再帰的に取得
    video_files = glob.glob(os.path.join(SPECIFIC_INPUT_DIR, "**/*.mp4"), recursive=True)

    if not video_files:
        print(f"対象ファイルが見つかりません: {SPECIFIC_INPUT_DIR}")
        return

    processed_trials = set()

    for video_path in video_files:
        v_name = os.path.basename(video_path)
        # ファイル名規則: {TrialID}_cam{0or1}.mp4 を想定
        trial_id = v_name.split("_cam")[0]
        cam_type = "upper" if "cam0" in v_name else "lower"
        
        # 出力先: training_data/yoshida/{trial_id}/{upper or lower}
        trial_dir = os.path.join(PARENT_DIR, "yoshida", trial_id)
        save_dir = os.path.join(trial_dir, cam_type)
        os.makedirs(os.path.join(save_dir, NORMALIZED_SUBDIR), exist_ok=True)
        temp_dir = os.path.join(save_dir, "temp")
        os.makedirs(temp_dir, exist_ok=True)

        print(f"🎬 [Processing] {v_name} as {cam_type}")
        cap = cv2.VideoCapture(video_path)
        id_stats = {}
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret: break
            
            results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
            
            if results.boxes.id is not None:
                ids = results.boxes.id.int().cpu().numpy()
                kpts_raw = results.keypoints.data.cpu().numpy()
                
                for tid, kraw in zip(ids, kpts_raw):
                    if tid not in id_stats:
                        id_stats[tid] = {'y_list': [], 'count': 0, 'last_kpts': None, 'csv_path': os.path.join(temp_dir, f"ID{tid}.csv")}
                        with open(id_stats[tid]['csv_path'], 'w', newline='') as f:
                            csv.writer(f).writerow(["frame_id"] + ROBUST_COLS)

                    # 肩の高さ(y座標)を保存（後で介助者を特定するため）
                    s_mid_y = np.nanmean([kraw[5, 1], kraw[6, 1]]) if kraw[5, 2] > 0.3 or kraw[6, 2] > 0.3 else np.nan
                    if not np.isnan(s_mid_y): id_stats[tid]['y_list'].append(s_mid_y)
                    
                    features, current_kpts = get_robust_features(kraw, id_stats[tid]['last_kpts'])
                    id_stats[tid]['last_kpts'] = current_kpts
                    id_stats[tid]['count'] += 1

                    with open(id_stats[tid]['csv_path'], 'a', newline='') as f:
                        csv.writer(f).writerow([frame_idx] + features)
            frame_idx += 1
        cap.release()

        # 介助者特定: 出現頻度が高く、かつ画面上部（肩の位置が低い数値）にいるID
        best_id = None
        if id_stats:
            max_dur = max(info['count'] for info in id_stats.values())
            # 8割以上出現している人の中から、平均的な肩の高さが最も高い（yが最小）人を選ぶ
            candidates = {tid: np.mean(info['y_list']) for tid, info in id_stats.items() 
                          if info['count'] > max_dur * 0.8 and info['y_list']}
            if candidates:
                best_id = min(candidates, key=candidates.get)
            else:
                best_id = max(id_stats, key=lambda k: id_stats[k]['count'])

        # メイン人物のCSVを確定
        if best_id is not None:
            src = id_stats[best_id]['csv_path']
            dst = os.path.join(save_dir, NORMALIZED_SUBDIR, "main_person.csv")
            shutil.move(src, dst)
            print(f"  -> Saved main person (ID:{best_id})")

        shutil.rmtree(temp_dir)
        processed_trials.add(trial_dir)

    # 全動画終了後、各試行ディレクトリで統合処理
    print("\n🔗 [Merging Cameras...]")
    for t_dir in processed_trials:
        merge_cameras(t_dir)

    print("\n✨ すべての解析と統合が完了しました。")

if __name__ == "__main__":
    main()