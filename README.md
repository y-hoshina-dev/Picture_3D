# picture_3D

単一静止画像から人物境界特徴点と深度特徴点を抽出し、`JSON/CSV/PNG/HTML` を出力するツールです。

対応入力:
- `JPEG/PNG/WebP/BMP`
- 最大 `3840x2160`（4K）

## ドキュメント方針
- 設計とフェーズ管理: `PLAN.md`
- 実行手順と運用: `README.md`
- 段階別処理時間の見方: `STAGE_TIMING.md`

## 無償利用ポリシー
- 本プロジェクトは無償で利用可能なOSSライブラリのみを採用します。
- 有償APIは使用しません。
- 非商用制限付きモデルは初期構成から除外します。

主要ライブラリ:
- 画像処理: `opencv-python`, `Pillow`, `scikit-image`
- 数値計算: `numpy`, `scipy`
- 可視化: `matplotlib`, `plotly`
- 推論: `torch`, `torchvision`, `timm`, `mediapipe`
- UI: `streamlit`, `gradio`

## 依存関係の競合メモ
- `starlette>=0.49.1` はこの環境では非推奨です。
- 理由:
  - `fastapi 0.115.12` は `starlette<0.47.0` を要求
  - `sse-starlette 3.2.0` は `starlette>=0.41.3` を要求
- 互換範囲の共通部分は `0.41.3 <= starlette < 0.47.0` です。

MediaPipe 互換メモ:
- 現在の実行環境（`mediapipe 0.10.32`）では `mediapipe.solutions` が提供されず、`SelfieSegmentation` API を直接利用できません。
- そのため `segmentation-backend=mediapipe/auto` でも `stub` へフォールバックする場合があります。
- `--segmentation-backend mediapipe --no-seg-fallback` で実行した場合は、互換性ヒント付きのエラーを返す実装です。

確認コマンド:
```powershell
.\.venv\Scripts\python -m pip check
```

## モデル選択（無償条件）
- 深度推定の第一候補: `MiDaS`
- 代替候補: `Depth Anything V2 Small`（商用条件を必ず再確認）
- 初期版で除外: `Depth Anything V2 Base/Large/Giant`（非商用制限）

## セットアップ（PowerShell）
1. 仮想環境を有効化
```powershell
.\.venv\Scripts\Activate.ps1
```

2. 依存関係をインストール
```powershell
python -m pip install -r requirements.txt
```

3. 整合性チェック
```powershell
python -m pip check
```

## 実行方法（CLI）
- ヘルプ
```powershell
.\.venv\Scripts\python src\main.py --help
```

- ダミー入力で実行
```powershell
.\.venv\Scripts\python src\main.py --dummy-input 1280x720 --output-dir .\samples\output
```

- 実画像で実行
```powershell
.\.venv\Scripts\python src\main.py --input .\samples\input\sample.jpg --output-dir .\samples\output
```

- セグメンテーション backend 指定
```powershell
.\.venv\Scripts\python src\main.py --input .\samples\input\sample.jpg --segmentation-backend mediapipe --seg-threshold 0.35 --output-dir .\samples\output
```

- 深度 backend 指定
```powershell
.\.venv\Scripts\python src\main.py --input .\samples\input\sample.jpg --depth-backend stub --depth-colormap jet --output-dir .\samples\output
```

- 深度 backend 指定（Depth Anything V2 Small）
```powershell
.\.venv\Scripts\python src\main.py --input .\samples\input\sample.jpg --depth-backend depthanythingv2 --depth-anything-model-id depth-anything/Depth-Anything-V2-Small-hf --output-dir .\samples\output
```

- 推論時リサイズ指定
```powershell
.\.venv\Scripts\python src\main.py --input .\samples\input\sample.jpg --inference-max-side 1280 --output-dir .\samples\output
```

- 設定ファイル指定
```powershell
.\.venv\Scripts\python src\main.py --dummy-input 640x360 --config .\config.example.yaml --output-dir .\samples\output
```

出力:
- `*_points.json`
- `*_boundary_points.csv`
- `*_depth_points.csv`
- `*_boundary_overlay.png`
- `*_depth_colormap.png`
- `*_depth_scatter3d.html`

## 実行方法（Web UI）
```powershell
.\.venv\Scripts\streamlit run src\ui\app.py
```

UIで確認できるもの:
- `日本語 / English` の表示切替（初期表示は日本語）
- 処理時間、特徴点数
- `stage_timings_ms`（表・グラフ・上位3工程）
- `JSON Preview` の折りたたみ表示（初期は閉じる、先頭20000文字まで）
- `Debug / Error Log` 表示枠（失敗時の例外スタックトレースとログ）
- 境界オーバーレイ画像、深度カラーマップ、3D散布図
- JSON/CSV/PNG/HTML のダウンロード

## 性能計測
- 標準ベンチマーク
```powershell
.\.venv\Scripts\python tools\benchmark.py --sizes 640x360,1280x720,1920x1080 --runs 3 --warmup 1 --segmentation-backend stub --depth-backend stub --inference-max-side 640 --output reports\performance_report.md
```

- backend比較レポート
```powershell
.\.venv\Scripts\python tools\backend_compare.py --size 1280x720 --runs 2 --include-midas --include-depthanythingv2 --output reports\backend_comparison.md
```

- 実画像サンプル検証（人物あり/なし）
```powershell
.\.venv\Scripts\python tools\validate_samples.py --inference-max-side 640 --segmentation-backend auto --depth-backend auto --output reports\sample_validation.md
```

主なレポート:
- `reports/performance_report.md`
- `reports/performance_report.json`
- `reports/backend_comparison.md`
- `reports/backend_comparison.json`
- `reports/sample_validation.md`
- `reports/sample_validation.json`

## テスト
```powershell
.\.venv\Scripts\python -m unittest discover -s tests -p "test_*.py" -v
```

## 終了コマンド
- 実行中プロセス停止: `Ctrl + C`
- 仮想環境を抜ける:
```powershell
deactivate
```
- PowerShell終了:
```powershell
exit
```
