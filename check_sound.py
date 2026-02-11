import os
# OMPエラー回避：他のライブラリをインポートする前に設定
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import whisper
import pandas as pd
import numpy as np
from pathlib import Path
from janome.tokenizer import Tokenizer

# --- 1. パス・設定エリア ---
# 指定された音声データと骨格CSVのパス
AUDIO_PATH = r"C:\Users\admin\ai_study\easyesn\test\test.mp4"
SKELETON_CSV_PATH = r"C:\Users\admin\ai_study\easyesn\test\combined_input.csv"
OUTPUT_CSV_PATH = r"C:\Users\admin\ai_study\easyesn\test\combined_with_audio_fixed.csv"

# 動画のFPS（骨格データの時間軸と合わせるための重要設定）
FPS = 25

# --- 2. 使用する単語リスト（combined_input.csvに基づく固定キーワード） ---
FIXED_KEYWORDS = [
    'いく', 'ひざ', 'まくら', '両手', '今日', '倒す', '入れる', '向ける', 
    '大変', '失礼', '担当', '挿入', '曲げる', '本日', '立てる', '置く', '背中'
]

# --- 3. 形態素解析の設定 ---
tokenizer = Tokenizer()

def get_tokens(text):
    """
    形態素解析を行い、名詞・動詞・形容詞を抽出。
    動詞と形容詞は「原形（基本形）」に変換して返す。
    """
    target_pos = ['名詞', '動詞', '形容詞']
    tokens = []
    
    for t in tokenizer.tokenize(text):
        pos_full = t.part_of_speech.split(',')
        pos_main = pos_full[0]
        
        if pos_main in target_pos:
            # 動詞・形容詞は「活用前の形（base_form）」に変換（例：「曲げた」→「曲げる」）
            if pos_main in ['動詞', '形容詞']:
                tokens.append(t.base_form)
            else:
                # 名詞はそのままの形で抽出
                tokens.append(t.surface)
    return tokens

# --- 4. 音声特徴量（減衰曲線）の生成 ---
def generate_decay_curve(length, start_frame):
    """
    単語が発話された瞬間を1.0とし、時間経過とともに0へ減衰する数値を生成。
    """
    curve = np.zeros(length)
    if 0 <= start_frame < length:
        val = 1.0
        # 1フレームごとに約10%ずつ減少（約30フレーム＝1秒でほぼ0になる設定）
        for i in range(start_frame, length):
            curve[i] = val
            val *= 0.90 
            if val < 0.001: break
    return curve

# --- 5. メイン処理 ---
def main():
    print("--- 音声・骨格統合プロセス開始 ---")
    
    # A. 骨格CSVの読み込み
    if not os.path.exists(SKELETON_CSV_PATH):
        print(f"❌ 骨格CSVが見つかりません: {SKELETON_CSV_PATH}")
        return
    
    df = pd.read_csv(SKELETON_CSV_PATH)
    # 既存の音声関連列(v_...)があれば削除して初期化
    df = df.drop(columns=[c for c in df.columns if c.startswith('v_')], errors='ignore')

    # B. 音声認識 (Whisper) の実行
    if not os.path.exists(AUDIO_PATH):
        print(f"❌ 音声ファイルが見つかりません: {AUDIO_PATH}")
        return

    print(f"🎙️ Whisperで音声認識中（large-v3モデル使用）...")
    # fp16=FalseはCPU環境での安定性のために設定
    model = whisper.load_model("large-v3")
    result = model.transcribe(AUDIO_PATH, language="ja", fp16=False)
    
    # 各発話セグメントを形態素解析して保存
    print("🔍 形態素解析を実行中（名詞・動詞・形容詞を抽出）...")
    segments_info = []
    for seg in result['segments']:
        segments_info.append({
            "start_time": seg['start'],
            "tokens": get_tokens(seg['text'])
        })

    # C. 特徴量のマッピング
    print(f"🔗 キーワード {len(FIXED_KEYWORDS)} 語をフレームに紐付け中...")
    total_frames = len(df)
    
    for word in FIXED_KEYWORDS:
        word_wave = np.zeros(total_frames)
        for seg in segments_info:
            # 形態素解析された単語リストの中にキーワードが含まれているかチェック
            if word in seg['tokens']:
                # 発話開始秒数をフレーム番号に変換
                start_frame = int(seg['start_time'] * FPS)
                # 減衰波形を重ね合わせる
                word_wave = np.maximum(word_wave, generate_decay_curve(total_frames, start_frame))
        
        # 新しい列として追加
        df[f"v_{word}"] = word_wave

    # D. 結果の保存
    # utf-8-sig を使うことでExcelで開いた際の文字化けを防ぐ
    df.to_csv(OUTPUT_CSV_PATH, index=False, encoding='utf-8-sig')
    
    print("\n" + "="*30)
    print(f"✨ 工程完了！")
    print(f"📁 保存先: {OUTPUT_CSV_PATH}")
    print(f"📊 最終データ形状: {df.shape} (行, 列)")
    print("="*30)

if __name__ == "__main__":
    main()