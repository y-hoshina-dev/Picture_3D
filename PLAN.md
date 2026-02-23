# 実装計画（画像特徴点抽出・プロットソフトウェア）

## 1. 目的とゴール
- 単一静止画像（JPEG/PNG/WebP/BMP、最大4K）から人物輪郭と奥行き特徴点を抽出する。
- 抽出結果を 2D オーバーレイ・深度カラーマップ・3D散布図で可視化する。
- PNG/CSV/JSON を出力し、CLI で再現可能な処理フローを提供する。
- 1080p 入力で 30 秒以内（CPU 動作保証、GPU 任意）を達成する。
- 利用ライブラリとモデルは無償利用可能なものに限定し、有償APIは使用しない。

## 2. スコープ
### 2.1 対象
- 単一画像のオフライン処理。
- 人物シルエット境界の特徴点抽出。
- 単眼深度推定に基づく深度特徴点抽出。
- 結果の可視化とエクスポート。

### 2.2 非対象（初期版）
- 動画・リアルタイム処理。
- 複数人物の個別トラッキング最適化。
- AR/3Dエンジン連携や点群形式（.ply/.pcd）出力。

## 3. 技術方針
- 言語/実行環境: Python 3.10+
- 画像処理: OpenCV, Pillow
- セグメンテーション（初期）: MediaPipe Selfie Segmentation
- 深度推定（初期）: MiDaS（MITライセンス）
- 特徴点処理: NumPy, scikit-image
- 可視化: Matplotlib（2D）, Plotly（3D）
- UI: まず CLI を実装、WebUI（Gradio）は後続フェーズで追加
- ライセンス方針: MIT/BSD/Apache-2.0 等の無償かつ商用利用可能ライセンスを採用
- 除外方針: 非商用制限（例: CC BY-NC）付きモデルは初期実装で採用しない

補足:
- 初期版は「動作安定性と速度」を優先し、SAM は拡張フェーズで切替可能な構成にする。
- Depth Anything V2 は公開情報上、Small は Apache-2.0、Base/Large/Giant は CC BY-NC-4.0 のため、無償かつ商用可条件では Small のみ候補とする。

## 4. アーキテクチャ計画
- `io`: 画像入力、前処理、出力保存（PNG/CSV/JSON）。
- `segmentation`: 人物マスク生成、信頼度マップ取得。
- `boundary_features`: 輪郭抽出、均等サンプリング、曲率算出、変曲点抽出。
- `depth_estimation`: 深度マップ推定、正規化、前景/中景/背景レイヤー分類。
- `depth_features`: 極値点、深度エッジ点、グリッドサンプル点抽出。
- `visualization`: オーバーレイ画像、深度カラーマップ、3D散布図生成。
- `pipeline`: 設定管理、処理オーケストレーション、計測ログ。

## 5. データ設計
### 5.1 JSON 出力（要件準拠）
```json
{
  "image_meta": { "width": 1920, "height": 1080 },
  "boundary_points": [
    { "id": 0, "x": 320, "y": 150, "curvature": 0.82, "confidence": 0.95 }
  ],
  "depth_points": [
    { "id": 0, "x": 320, "y": 150, "depth": 0.34, "layer": "foreground" }
  ]
}
```

### 5.2 補足メタ情報（実装で追加推奨）
- `processing_time_ms`
- `models`（segmentation/depth のモデル名）
- `params`（しきい値、サンプル点数、グリッド間隔）

## 6. 実装フェーズ

### フェーズ1: プロジェクト基盤整備
成果物:
- ディレクトリ構成、依存管理、実行エントリポイント（CLI）
- 設定ファイル（YAML/JSON）とロガー

作業:
- 依存ライブラリ導入（opencv-python, pillow, numpy, scikit-image, matplotlib, plotly, torch, mediapipe）
- `src/` 配下モジュール分割
- 入出力スキーマの型定義（dataclass/pydantic いずれか）

完了条件:
- ダミー入力で CLI が一連処理を呼び出せる

### フェーズ2: 人物境界特徴点抽出
成果物:
- 人物マスク生成
- 輪郭点列、均等サンプル点、曲率・変曲点抽出

作業:
- マスク後処理（ノイズ除去、穴埋め）
- 輪郭追跡（ピクセル単位）
- 曲率計算（局所3点または窓関数法）
- 信頼度付与（セグメンテーション確率を参照）

完了条件:
- 境界線特徴点が JSON/CSV へ出力可能
- オーバーレイ PNG で視覚確認可能

### フェーズ3: 深度特徴点抽出
成果物:
- 深度マップ生成
- `(x, y, d)` 特徴点（極値、深度エッジ、グリッド）

作業:
- MiDaS 推論・深度正規化
- 深度勾配計算で急峻エッジ抽出
- 深度値からレイヤー（foreground/midground/background）分類

完了条件:
- 深度特徴点が JSON/CSV へ出力可能
- 深度カラーマップ PNG 生成

### フェーズ4: 可視化統合
成果物:
- 2D 境界オーバーレイ
- 深度カラーマップ
- 3D散布図（Plotly HTML または画像）

作業:
- 点の属性（曲率・深度）に応じた色/サイズマッピング
- インタラクティブ表示（ズーム/回転/hover 情報）

完了条件:
- 1コマンドで可視化成果物が一式出力される

### フェーズ5: 性能最適化と品質保証
成果物:
- 計測レポート
- テストコード

作業:
- 1080p で 30 秒以内目標のボトルネック分析
- 前処理の解像度調整・推論モデル軽量化オプション
- 単体/結合テスト、異常系テスト

完了条件:
- 主要テスト通過
- 性能要件の達成または制約付き達成条件を明文化

### フェーズ6: WebUI（任意拡張）
成果物:
- Gradio ベースの簡易 UI

作業:
- 画像アップロード、パラメータ指定、結果プレビュー
- JSON/CSV/PNG ダウンロード

完了条件:
- CLI と同等の主要機能を UI で実行可能

## 7. 具体タスク分解（初回実装）
1. CLI の引数仕様を定義（入力パス、出力先、モデル選択、しきい値）。
2. 入力画像ローダとフォーマット検証を実装。
3. 人物マスク抽出・輪郭トレースを実装。
4. 境界点の均等サンプリングと曲率計算を実装。
5. 深度推定・正規化と深度特徴点抽出を実装。
6. JSON/CSV/PNG/3D 可視化出力を実装。
7. サンプル画像で性能測定し、パラメータ調整。
8. テストとドキュメント整備。

## 8. ディレクトリ案
```text
picture_3D/
  PLAN.md
  README.md
  requirements.txt
  src/
    main.py
    pipeline.py
    config.py
    io/
      image_io.py
      export.py
    segmentation/
      person_segmenter.py
    features/
      boundary.py
      depth.py
    depth/
      depth_estimator.py
    visualization/
      overlay.py
      scatter3d.py
  tests/
    test_boundary.py
    test_depth.py
    test_pipeline.py
  samples/
    input/
    output/
```

## 9. テスト計画
- 正常系:
  - 各入力フォーマット（JPEG/PNG/WebP/BMP）で処理完了。
  - JSON スキーマ準拠。
  - 可視化成果物が生成される。
- 精度確認:
  - 境界点が輪郭近傍に分布しているかを目視+簡易距離指標で評価。
  - 深度点の前後関係が画像内容と整合するか確認。
- 性能確認:
  - 1080p 入力で処理時間計測（複数枚平均）。
- 異常系:
  - 非対応形式、破損画像、巨大画像、人物非存在画像のハンドリング。

## 10. リスクと対策
- 人物抽出が不安定: マスク後処理と閾値調整、モデル切替可能設計。
- 深度推定の相対スケール問題: 正規化規約を固定し、レイヤー分類基準を明文化。
- CPU での遅延: 軽量モデル/入力リサイズ/推論回数削減オプションを用意。
- 可視化負荷: 点数上限やサンプリング率を設定可能にする。
- ライセンス不整合: 依存追加時にライセンス確認を必須化し、非商用制限モデルを自動チェックする。

## 11. マイルストーン（目安）
- M1: フェーズ1完了（基盤+CLI骨格）
- M2: フェーズ2完了（境界特徴点）
- M3: フェーズ3完了（深度特徴点）
- M4: フェーズ4完了（可視化統合）
- M5: フェーズ5完了（性能・品質）
- M6: フェーズ6完了（WebUI任意）

## 12. 受け入れ基準
- 指定フォーマット画像を入力し、JSON/CSV/PNG が生成される。
- `boundary_points` と `depth_points` が要件に沿った属性を持つ。
- 3D 散布図で `(x, y, d)` を確認できる。
- 1080p の代表入力で 30 秒以内（CPU）を達成、または達成条件を文書化できる。
- 採用ライブラリ/モデルが無償利用可能であり、ライセンス一覧を成果物として提示できる。

## 13. ドキュメント役割分担
- `PLAN.md`: 実装計画、フェーズ、受け入れ基準、リスク管理を定義する。
- `README.md`: 環境構築、実行方法、依存ライブラリ運用（無償/有償、競合、代替）を管理する。
- 運用ルール:
  - 実装手順や環境コマンドの更新は `README.md` を一次情報として更新する。
  - 設計変更や要件変更は `PLAN.md` を更新する。

## 14. 実装ステータス（2026-02-22）
- フェーズ1: 完了（CLI基盤、設定、入出力、スキーマ）
- フェーズ2: 完了（人物マスク、輪郭点、曲率、信頼度）
- フェーズ3: 完了（深度推定 backend 切替、特徴点抽出、fallback）
- フェーズ4: 完了（2D/深度/3D可視化、Web UI）
- フェーズ5: 完了（性能計測、段階別 timing、ベンチレポート、backend比較）
- フェーズ6: 進行中（WebUI拡張）

直近で実装済み:
- `stage_timings_ms` を JSON/CLI/UI/benchmark で確認可能化
- benchmark レポートに `slowest_stage` / `slowest_stage_ms` を追加
- Streamlit UI で stage timing の表・棒グラフ・上位3工程表示を追加
- Streamlit UI に `Debug / Error Log` 表示枠を追加（例外トレースとログを表示）
- Streamlit UI に `日本語 / English` の全面切替を追加
- `JSON Preview` を折りたたみ表示に変更（初期は閉じる）
- 深度backendに `depthanythingv2`（Depth Anything V2 Small想定）を追加
- `README.md` の文字化けを解消し、無償/競合/代替/実行手順を再整理
- 実画像サンプル（人物あり/なし）の検証ツールとレポート出力を追加
- backend 比較レポート生成ツールを追加

残タスク:
- Gradio 版の追加可否判断（Streamlit 維持か二重提供か）

判定:
- フェーズ6前に必要な作業（性能・品質・ドキュメント・比較検証）は完了。

制約メモ:
- 現在環境の `mediapipe 0.10.32` では `mediapipe.solutions` 非搭載のため、人物セグメンテーションは `stub` フォールバックを利用する構成。

## 15. ステレオ画像生成機能 仕様（v1.1）
目的:
- 既存の「疑似3Dモデリング」機能を廃止し、深度情報からステレオ画像を生成する機能へ置き換える。
- 既存の深度推定・特徴点抽出ロジックは維持し、表示/出力層のみ拡張する。
- 実装は無償OSS（`numpy`, `opencv-python`）のみを使用する。

対象範囲:
- WebUI の「深度表示モード」に `stereo` を追加する。
- 既存 CLI の主要挙動は維持し、CLI拡張は後続タスクで判断する。
- JSON/CSV スキーマ本体は維持し、`params` と成果物ファイルを追加する。

入力:
- 元画像: `image_bgr`（BGR, `H x W x 3`）
- 深度: `depth_map`（`H x W`, `0.0=手前`, `1.0=奥`）
- パラメータ:
  - `max_disparity_px`（例: `2..80`, 既定 `24`）
  - `focal_plane_depth`（`0.0..1.0`, 既定 `0.40`）
  - `fill_holes`（既定 `true`）
  - `swap_lr`（既定 `false`）
  - `anaglyph_enable`（既定 `true`）

視差と投影定義:
- 視差量:
  - `disp(x, y) = (focal_plane_depth - depth(x, y)) * max_disparity_px`
- 投影先（必須修正反映）:
  - `x_left = x - disp / 2`
  - `x_right = x + disp / 2`
- 期待動作:
  - 前景（`depth < focal_plane_depth`）ほど絶対視差が大きくなる。
  - 前景は左画像で左方向、右画像で右方向へシフトする。

オクルージョン/補完:
- 画素衝突解決は z-buffer（手前優先）で処理する。
- 欠損補完:
  - 欠損連続長 `>= 8px` は両端平均補間を適用する。
  - 欠損連続長 `< 8px` は水平方向 nearest 補完を適用する。
  - `fill_holes=false` の場合は補完を行わない。

`swap_lr` の定義:
- `swap_lr=true` は「生成後の左右画像を入れ替える」動作とする。
- これは平行法/交差法の切り替えに相当する。
- アナグリフ生成時も、入れ替え後の左右画像を入力として使用する。

アナグリフ仕様（red-cyan）:
- BGR画像前提で以下の合成式を適用する:
  - `anaglyph[:, :, 2] = left[:, :, 2]`（R）
  - `anaglyph[:, :, 1] = right[:, :, 1]`（G）
  - `anaglyph[:, :, 0] = right[:, :, 0]`（B）
- v1 ではカラー直結合成を採用し、輝度ベース合成は拡張項目とする。

UI仕様:
- 既存「疑似3Dモデリング」関連UIは削除する。
- `depth_point_display_mode` に `stereo` を追加する。
- `stereo` モードで以下の設定UIを表示する:
  - `max_disparity_px`
  - `focal_plane_depth`
  - `fill_holes`
  - `swap_lr`
  - `anaglyph_enable`
- 表示は `left/right`、`side-by-side`、`anaglyph`（有効時）を提供する。

成果物出力:
- 追加ファイル:
  - `*_stereo_left.png`
  - `*_stereo_right.png`
  - `*_stereo_sbs.png`
  - `*_stereo_anaglyph.png`（`anaglyph_enable=true` のときのみ）
- JSON `params` 追加:
  - `stereo_enabled`
  - `stereo_max_disparity_px`
  - `stereo_focal_plane_depth`
  - `stereo_fill_holes`
  - `stereo_swap_lr`
  - `stereo_anaglyph_enable`
- `stage_timings_ms` に `stereo_generation` を追加する。

性能要件と計測条件:
- 目標: 1080p 入力で `stereo_generation <= 3秒`（CPU）。
- 計測ログには以下を必須記録する:
  - OS / Python バージョン / CPU論理コア数 / RAM容量
  - 実行モード（CPU/GPU）
  - 入力解像度 / パラメータ
- 判定は同一環境での複数回平均（ウォームアップ1回 + 本計測3回）で行う。

受け入れ基準:
- 「疑似3Dモデリング」が廃止され、`stereo` モードへ置換されている。
- 前景ほど視差絶対値が大きく、方向が定義どおり（左画像は左、右画像は右）である。
- `swap_lr` で左右画像が入れ替わり、anaglyph も同一規則で反映される。
- `anaglyph_enable=false` の場合、`*_stereo_anaglyph.png` は生成されない。
- 既存機能の回帰確認:
  - 自動: 既存 `tests` 一式が通過
  - 手動: UI表示、ダウンロード、既存3D dots/overlay の動作確認

## 16. 多視点生成・切替機能 仕様（v1.1）
目的:
- OpenCVベースで深度マップから多視点画像を生成し、スライダーで左右視点を連続確認できるようにする。
- `Source / Stereo / Multi-view` を同一UIで即時切替し、同一推論結果を再利用する（再推論しない）。

表示モード:
- `source`: 元画像表示
- `stereo`: 既存ステレオ表示（left/right/SBS/anaglyph）
- `multiview`: 単一ビューを `view_pos` スライダーで連続移動表示

入力:
- `image_bgr`（`H x W x 3`）
- `depth_map`（`H x W`, `0.0=手前`, `1.0=奥`）
- パラメータ:
  - `view_pos`（`-1.0 .. +1.0`, 既定 `0.0`）
  - `max_disparity_px`（`2 .. 80`, 既定 `24`）
  - `focal_plane_depth`（`0.0 .. 1.0`, 既定 `0.40`）
  - `fill_holes`（既定 `true`）

投影式（符号定義を固定）:
- `disp = (focal_plane_depth - depth) * max_disparity_px`（手前で正）
- `parallax = -disp = (depth - focal_plane_depth) * max_disparity_px`
- `x_view = x - view_pos * parallax`
- 備考:
  - `view_pos < 0` は左視点側、`view_pos > 0` は右視点側
  - 前景と背景で移動方向が逆になる（正しい視差挙動）

ステレオ等価性（式レベルで固定）:
- `x_left  = x - disp / 2`
- `x_right = x + disp / 2`
- `view_pos = -0.5` のとき:
  - `x_view = x - (-0.5) * parallax = x + parallax / 2 = x - disp / 2 = x_left`
- `view_pos = +0.5` のとき:
  - `x_view = x - (+0.5) * parallax = x - parallax / 2 = x + disp / 2 = x_right`

オクルージョン/補完:
- z-buffer（手前優先）で画素衝突を解決
- 欠損補完:
  - 連続欠損 `>= 8px`: 両端平均補間
  - 連続欠損 `< 8px`: 水平方向 nearest 補完
  - `fill_holes=false`: 補完なし

プリセット（多視点・ステレオ共通）:
- `弱`: `max_disparity_px=8`,  `focal_plane_depth=0.40`
- `中`: `max_disparity_px=24`, `focal_plane_depth=0.40`
- `強`: `max_disparity_px=48`, `focal_plane_depth=0.35`
- `極大`: `max_disparity_px=80`, `focal_plane_depth=0.30`

UI状態保持:
- セッション中は以下を保持:
  - 最終 `view_mode`
  - `view_pos`
  - 視差パラメータ（`max_disparity_px`, `focal_plane_depth`, `fill_holes`）
- モード切替時も値はリセットしない。

性能要件:
- リアルタイム生成方式:
  - スライダー更新ごとの `multiview_generation <= 200ms`（CPU目標）
- キャッシュ方式（必要時）:
  - 初期生成（例: 41視点） `<= 10秒`
  - 切替レイテンシ `<= 16ms`

出力スコープ（v1）:
- `multiview` は表示のみをv1スコープとする（現在視点PNG保存はv1スコープ外）。
- `params` 追記:
  - `view_mode`
  - `multiview_view_pos`
  - `multiview_max_disparity_px`
  - `multiview_focal_plane_depth`
  - `multiview_fill_holes`
- `stage_timings_ms` 追記:
  - `multiview_generation`

受け入れ基準:
- `Source / Stereo / Multi-view` の切替が再推論なしで動作する。
- `view_pos=0.0` で投影シフトはゼロ（欠損補完差分を除き元画像と同一）。
- `view_pos=±1.0` で最大視差が生じる。
- 前景ほど視差絶対値が大きく、前景/背景の相対移動方向が正しい。
- 既存機能（ステレオ、深度可視化、ダウンロード、テスト）に回帰がない。
