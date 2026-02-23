from __future__ import annotations

from typing import Final


LANGUAGES: Final[tuple[str, str]] = ("ja", "en")
LANGUAGE_DISPLAY_NAMES: Final[dict[str, str]] = {
    "ja": "日本語",
    "en": "English",
}

TRANSLATIONS: Final[dict[str, dict[str, str]]] = {
    "app_title": {
        "ja": "picture_3D Web UI",
        "en": "picture_3D Web UI",
    },
    "app_caption": {
        "ja": "単一画像の特徴点抽出パイプラインを実行し、結果を確認します。",
        "en": "Run a single-image feature extraction pipeline and inspect outputs.",
    },
    "language_selector_label": {
        "ja": "言語 / Language",
        "en": "Language / 言語",
    },
    "section_runtime": {
        "ja": "実行設定",
        "en": "Runtime",
    },
    "label_log_level": {
        "ja": "ログレベル",
        "en": "log_level",
    },
    "label_use_gpu": {
        "ja": "GPUが利用可能なら使用",
        "en": "use_gpu_if_available",
    },
    "section_segmentation": {
        "ja": "セグメンテーション",
        "en": "Segmentation",
    },
    "label_segmentation_backend": {
        "ja": "セグメンテーション backend",
        "en": "segmentation_backend",
    },
    "label_segmentation_threshold": {
        "ja": "セグメンテーション閾値",
        "en": "segmentation_threshold",
    },
    "label_segmentation_model_selection": {
        "ja": "model_selection",
        "en": "segmentation_model_selection",
    },
    "label_segmentation_fallback": {
        "ja": "segmentation fallback to stub",
        "en": "segmentation_fallback_to_stub",
    },
    "section_depth": {
        "ja": "深度推定",
        "en": "Depth",
    },
    "label_depth_backend": {
        "ja": "深度 backend",
        "en": "depth_backend",
    },
    "label_depth_model_type": {
        "ja": "MiDaSモデル種別",
        "en": "depth_midas_model_type",
    },
    "label_depth_anything_model_id": {
        "ja": "Depth Anything V2 model id",
        "en": "depth_anything_model_id",
    },
    "label_depth_fallback": {
        "ja": "depth fallback to stub",
        "en": "depth_fallback_to_stub",
    },
    "section_feature_visualization": {
        "ja": "特徴点と可視化",
        "en": "Feature and Visualization",
    },
    "label_inference_max_side": {
        "ja": "推論用最大辺 (0=無効)",
        "en": "inference_max_side (0=disable)",
    },
    "label_boundary_sample_count": {
        "ja": "boundary_sample_count",
        "en": "boundary_sample_count",
    },
    "label_depth_grid_step": {
        "ja": "depth_grid_step",
        "en": "depth_grid_step",
    },
    "label_depth_edge_point_count": {
        "ja": "depth_edge_point_count",
        "en": "depth_edge_point_count",
    },
    "label_depth_colormap": {
        "ja": "depth_colormap",
        "en": "depth_colormap",
    },
    "label_upload_image": {
        "ja": "画像をアップロード",
        "en": "Upload image",
    },
    "label_use_dummy_input": {
        "ja": "ダミー入力を使う",
        "en": "Use dummy input",
    },
    "label_dummy_width": {
        "ja": "dummy width",
        "en": "dummy width",
    },
    "label_dummy_height": {
        "ja": "dummy height",
        "en": "dummy height",
    },
    "button_run_pipeline": {
        "ja": "パイプライン実行",
        "en": "Run Pipeline",
    },
    "error_upload_or_dummy": {
        "ja": "画像をアップロードするか、ダミー入力を有効化してください。",
        "en": "Upload an image or enable dummy input.",
    },
    "spinner_processing": {
        "ja": "処理中...",
        "en": "Processing...",
    },
    "error_pipeline_failed": {
        "ja": "パイプライン実行に失敗しました。Debug / Error Log を確認してください。",
        "en": "Pipeline failed. Check Debug / Error Log.",
    },
    "metric_processing_time_ms": {
        "ja": "処理時間(ms)",
        "en": "processing_time_ms",
    },
    "metric_boundary_points": {
        "ja": "boundary_points",
        "en": "boundary_points",
    },
    "metric_depth_points": {
        "ja": "depth_points",
        "en": "depth_points",
    },
    "heading_stage_timings": {
        "ja": "stage_timings_ms",
        "en": "stage_timings_ms",
    },
    "chart_stage_timings_title": {
        "ja": "工程別処理時間 (ms)",
        "en": "Stage Timings (ms)",
    },
    "metric_slow_stage": {
        "ja": "重い工程 {rank}",
        "en": "slow_stage_{rank}",
    },
    "heading_models": {
        "ja": "models",
        "en": "models",
    },
    "heading_params": {
        "ja": "params",
        "en": "params",
    },
    "caption_boundary_overlay": {
        "ja": "境界オーバーレイ",
        "en": "Boundary Overlay",
    },
    "caption_depth_colormap": {
        "ja": "深度カラーマップ",
        "en": "Depth Colormap",
    },
    "chart_depth_points_title": {
        "ja": "深度特徴点",
        "en": "Depth Feature Points",
    },
    "tab_boundary_points": {
        "ja": "Boundary Points",
        "en": "Boundary Points",
    },
    "tab_depth_points": {
        "ja": "Depth Points",
        "en": "Depth Points",
    },
    "section_downloads": {
        "ja": "ダウンロード",
        "en": "Downloads",
    },
    "button_download_file": {
        "ja": "{filename} をダウンロード",
        "en": "Download {filename}",
    },
    "json_preview_title": {
        "ja": "JSON Preview",
        "en": "JSON Preview",
    },
    "json_preview_truncated_note": {
        "ja": "表示は先頭 {limit} 文字までです（元サイズ: {total} 文字）。",
        "en": "Preview is limited to the first {limit} characters (original: {total}).",
    },
    "section_debug_log": {
        "ja": "Debug / Error Log",
        "en": "Debug / Error Log",
    },
    "caption_debug_last_updated": {
        "ja": "最終更新: {updated_at}",
        "en": "last_updated: {updated_at}",
    },
    "error_latest_run_failed": {
        "ja": "直近の実行は失敗しました。下のログを確認してください。",
        "en": "Latest run failed. Check details in the log box below.",
    },
    "label_debug_log_text": {
        "ja": "debug_error_log",
        "en": "debug_error_log",
    },
    "text_no_logs_yet": {
        "ja": "ログはまだありません。",
        "en": "No logs yet.",
    },
    "button_clear_debug_log": {
        "ja": "デバッグログをクリア",
        "en": "Clear debug log",
    },
    "log_error_header": {
        "ja": "[ERROR]",
        "en": "[ERROR]",
    },
    "log_info_header": {
        "ja": "[LOG]",
        "en": "[LOG]",
    },
    "caption_sidebar_hover_help": {
        "ja": "各項目の ? にマウスオーバーすると機能説明を表示します。",
        "en": "Hover over each ? icon to see a description of the setting.",
    },
    "help_ui_language": {
        "ja": "UI表示言語を切り替えます。",
        "en": "Switch the UI display language.",
    },
    "help_log_level": {
        "ja": "実行時ログの出力レベルを指定します。",
        "en": "Set log verbosity for pipeline execution.",
    },
    "help_use_gpu": {
        "ja": "有効時は深度推定でGPU利用を試みます。",
        "en": "When enabled, depth estimation attempts to use GPU.",
    },
    "help_segmentation_backend": {
        "ja": "人物領域抽出に使う方式を選択します。",
        "en": "Choose the backend used for person segmentation.",
    },
    "help_segmentation_threshold": {
        "ja": "人物マスクの二値化しきい値です。",
        "en": "Threshold used to binarize the segmentation mask.",
    },
    "help_segmentation_model_selection": {
        "ja": "MediaPipeモデルの切替設定です。",
        "en": "Model selection flag for MediaPipe segmentation.",
    },
    "help_segmentation_fallback": {
        "ja": "失敗時にstubセグメンテーションへ切り替えるかを指定します。",
        "en": "Allow fallback to stub segmentation when backend fails.",
    },
    "help_depth_backend": {
        "ja": "深度推定バックエンドを選択します。",
        "en": "Choose the depth-estimation backend.",
    },
    "help_depth_model_type": {
        "ja": "MiDaS利用時のモデル種別です。",
        "en": "MiDaS model type used when backend is MiDaS.",
    },
    "help_depth_anything_model_id": {
        "ja": "Depth Anything V2のHugging FaceモデルIDです。",
        "en": "Hugging Face model ID for Depth Anything V2.",
    },
    "help_depth_fallback": {
        "ja": "深度推定失敗時にstubへフォールバックするかを指定します。",
        "en": "Allow fallback to stub depth when backend fails.",
    },
    "help_inference_max_side": {
        "ja": "推論時の最大辺サイズ。0でリサイズ無効。",
        "en": "Max side length used during inference. 0 disables resize.",
    },
    "help_boundary_sample_count": {
        "ja": "輪郭上の均等サンプリング点数です。",
        "en": "Number of evenly sampled points on the boundary contour.",
    },
    "help_depth_grid_step": {
        "ja": "深度グリッド特徴点の間隔（ピクセル）です。",
        "en": "Grid interval in pixels for depth feature sampling.",
    },
    "help_depth_edge_point_count": {
        "ja": "深度エッジから抽出する点数です。",
        "en": "Number of depth-edge feature points to extract.",
    },
    "label_depth_level_count": {
        "ja": "深度付けレベル",
        "en": "Depth layering levels",
    },
    "help_depth_level_count": {
        "ja": "深度を何段階で層分けするかを指定します。3で従来互換です。",
        "en": "Set how many levels to quantize depth layers into. 3 keeps legacy behavior.",
    },
    "label_depth_feature_resolution": {
        "ja": "深度特徴点の分解能",
        "en": "Depth feature resolution",
    },
    "help_depth_feature_resolution": {
        "ja": "粗い/標準/高精細を選ぶと深度点の密度を自動設定します。カスタムで個別調整できます。",
        "en": "Choose a preset to control depth-point density automatically, or use custom.",
    },
    "depth_feature_resolution_coarse": {
        "ja": "粗い",
        "en": "Coarse",
    },
    "depth_feature_resolution_balanced": {
        "ja": "標準",
        "en": "Balanced",
    },
    "depth_feature_resolution_fine": {
        "ja": "高精細",
        "en": "Fine",
    },
    "depth_feature_resolution_ultra": {
        "ja": "最高精細",
        "en": "Ultra",
    },
    "depth_feature_resolution_custom": {
        "ja": "カスタム",
        "en": "Custom",
    },
    "caption_depth_resolution_values": {
        "ja": "適用値: depth_grid_step={grid_step}, depth_edge_point_count={edge_count}",
        "en": "Applied values: depth_grid_step={grid_step}, depth_edge_point_count={edge_count}",
    },
    "help_depth_colormap": {
        "ja": "深度可視化PNGのカラーマップを指定します。",
        "en": "Colormap used for depth visualization PNG.",
    },
    "help_upload_image": {
        "ja": "処理対象の画像ファイルを選択します。",
        "en": "Select an image file to process.",
    },
    "help_use_dummy_input": {
        "ja": "実画像の代わりにダミー画像で動作確認します。",
        "en": "Use a generated dummy image instead of an uploaded file.",
    },
    "help_dummy_width": {
        "ja": "ダミー画像の幅（px）です。",
        "en": "Width in pixels for dummy input image.",
    },
    "help_dummy_height": {
        "ja": "ダミー画像の高さ（px）です。",
        "en": "Height in pixels for dummy input image.",
    },
    "help_run_pipeline": {
        "ja": "現在の設定で抽出パイプラインを実行します。",
        "en": "Run the extraction pipeline with current settings.",
    },
    "caption_depth_default_view": {
        "ja": "初期表示は全点が収まる斜め視点です（X=横、Y=縦、Z=深度）。",
        "en": "Default view is an all-points oblique view (X=horizontal, Y=vertical, Z=depth).",
    },
    "label_depth_point_display_mode": {
        "ja": "深度特徴点の表示モード",
        "en": "Depth points display mode",
    },
    "help_depth_point_display_mode": {
        "ja": "3Dドット表示、元画像オーバーレイ、元画像色3Dマップ、ステレオ機能を切り替えます。",
        "en": "Switch between 3D dots, source-image overlay, source-color 3D map, and stereo features.",
    },
    "depth_point_display_mode_scatter3d": {
        "ja": "3Dドット",
        "en": "3D dots",
    },
    "depth_point_display_mode_source_overlay": {
        "ja": "元画像オーバーレイ",
        "en": "Source image overlay",
    },
    "depth_point_display_mode_source_mapped_3d": {
        "ja": "元画像色3Dマップ",
        "en": "Source-color 3D map",
    },
    "depth_point_display_mode_stereo": {
        "ja": "ステレオ生成",
        "en": "Stereo generation",
    },
    "warning_source_image_not_available": {
        "ja": "元画像プレビューが見つからないため、3Dドット表示を利用してください。",
        "en": "Source image preview is unavailable. Use 3D dots view instead.",
    },
    "warning_depth_map_not_available": {
        "ja": "深度マップが見つからないため、ステレオ/多視点生成を表示できません。",
        "en": "Depth map is unavailable, so stereo/multi-view generation cannot be shown.",
    },
    "caption_depth_points_overlay": {
        "ja": "元画像 + 深度特徴点オーバーレイ",
        "en": "Source image + depth-point overlay",
    },
    "caption_depth_points_source_mapped": {
        "ja": "元画像のRGBを3D特徴点座標へ分解マッピング",
        "en": "Source-image RGB decomposed onto 3D feature-point coordinates",
    },
    "label_stereo_max_disparity_px": {
        "ja": "最大視差 (px)",
        "en": "max_disparity_px",
    },
    "help_stereo_max_disparity_px": {
        "ja": "前景/背景の横方向のずれ量をピクセル単位で指定します。",
        "en": "Maximum horizontal disparity in pixels.",
    },
    "label_stereo_focal_plane_depth": {
        "ja": "焦点面深度",
        "en": "focal_plane_depth",
    },
    "help_stereo_focal_plane_depth": {
        "ja": "この深度を基準に手前/奥の視差方向と大きさを決定します。",
        "en": "Reference depth used to compute disparity direction and amount.",
    },
    "caption_stereo_default_values": {
        "ja": "既定値: 最大視差={disparity}px, 焦点面深度={focal}",
        "en": "Defaults: max_disparity={disparity}px, focal_plane_depth={focal}",
    },
    "label_stereo_presets": {
        "ja": "視差プリセット",
        "en": "Disparity presets",
    },
    "help_stereo_presets": {
        "ja": "最大視差(px)と焦点面深度を同時に切り替えます。",
        "en": "Apply max disparity and focal-plane depth together.",
    },
    "button_stereo_preset_weak": {
        "ja": "弱",
        "en": "Weak",
    },
    "button_stereo_preset_medium": {
        "ja": "中",
        "en": "Medium",
    },
    "button_stereo_preset_strong": {
        "ja": "強",
        "en": "Strong",
    },
    "button_stereo_preset_extreme": {
        "ja": "極大",
        "en": "Extreme",
    },
    "label_stereo_fill_holes": {
        "ja": "欠損補完を有効化",
        "en": "fill_holes",
    },
    "help_stereo_fill_holes": {
        "ja": "オクルージョンで欠けた画素を水平方向に補完します。",
        "en": "Fill occlusion holes with horizontal interpolation.",
    },
    "label_stereo_swap_lr": {
        "ja": "左右画像を入れ替え",
        "en": "swap_lr",
    },
    "help_stereo_swap_lr": {
        "ja": "左右画像を入れ替え、平行法/交差法を切り替えます。",
        "en": "Swap left and right views (parallel/cross viewing).",
    },
    "label_stereo_anaglyph_enable": {
        "ja": "アナグリフを生成",
        "en": "anaglyph_enable",
    },
    "help_stereo_anaglyph_enable": {
        "ja": "red-cyan アナグリフ画像を生成します。",
        "en": "Generate a red-cyan anaglyph image.",
    },
    "caption_stereo_generation_time": {
        "ja": "ステレオ生成時間: {ms} ms",
        "en": "Stereo generation time: {ms} ms",
    },
    "caption_stereo_left": {
        "ja": "左画像",
        "en": "Left view",
    },
    "caption_stereo_right": {
        "ja": "右画像",
        "en": "Right view",
    },
    "caption_stereo_sbs": {
        "ja": "サイドバイサイド",
        "en": "Side-by-side",
    },
    "caption_stereo_anaglyph": {
        "ja": "アナグリフ (Red-Cyan)",
        "en": "Anaglyph (Red-Cyan)",
    },
    "label_stereo_compare_mode": {
        "ja": "表示切替",
        "en": "Preview mode",
    },
    "help_stereo_compare_mode": {
        "ja": "元画像、ステレオ、多視点の出力を切り替えて確認します。",
        "en": "Switch between source, stereo, and multiview outputs.",
    },
    "stereo_compare_mode_source": {
        "ja": "元画像",
        "en": "Source",
    },
    "stereo_compare_mode_stereo": {
        "ja": "ステレオ",
        "en": "Stereo",
    },
    "stereo_compare_mode_multiview": {
        "ja": "多視点",
        "en": "Multiview",
    },
    "label_multiview_view_pos": {
        "ja": "視点位置",
        "en": "view_pos",
    },
    "help_multiview_view_pos": {
        "ja": "-1.0(左)〜+1.0(右)で仮想カメラ位置を移動します。",
        "en": "Move virtual camera position from -1.0 (left) to +1.0 (right).",
    },
    "caption_stereo_source": {
        "ja": "元画像（比較用）",
        "en": "Source image (reference)",
    },
    "caption_multiview_generation_time": {
        "ja": "多視点生成時間: {ms} ms",
        "en": "Multiview generation time: {ms} ms",
    },
    "caption_multiview_view": {
        "ja": "多視点プレビュー (view_pos={view_pos})",
        "en": "Multiview preview (view_pos={view_pos})",
    },
    "label_pseudo_modeling_enable": {
        "ja": "擬似3Dモデリングを有効化",
        "en": "Enable pseudo 3D modeling",
    },
    "help_pseudo_modeling_enable": {
        "ja": "元画像ドットから側面テクスチャ面を生成し、疑似的な厚み表現を追加します。",
        "en": "Generate a side texture plane from source-image dots for pseudo thickness.",
    },
    "label_pseudo_modeling_side": {
        "ja": "側面テクスチャの配置",
        "en": "Side texture placement",
    },
    "help_pseudo_modeling_side": {
        "ja": "どちら側に側面テクスチャ面を配置するかを選択します。",
        "en": "Choose which side to place the side-texture plane.",
    },
    "pseudo_modeling_side_right": {
        "ja": "右側",
        "en": "Right side",
    },
    "pseudo_modeling_side_left": {
        "ja": "左側",
        "en": "Left side",
    },
    "label_pseudo_modeling_offset_ratio": {
        "ja": "側面テクスチャの距離比率",
        "en": "Side texture distance ratio",
    },
    "help_pseudo_modeling_offset_ratio": {
        "ja": "主点群から側面テクスチャ面までの距離をX幅比率で指定します。",
        "en": "Distance from main point cloud to side texture plane, as X-span ratio.",
    },
    "label_pseudo_modeling_sampling_step": {
        "ja": "側面テクスチャの間引き間隔",
        "en": "Side texture sampling step",
    },
    "help_pseudo_modeling_sampling_step": {
        "ja": "側面面に配置する点の間引き間隔です。値が大きいほど軽量になります。",
        "en": "Sampling stride for side-plane dots. Higher values are lighter.",
    },
    "label_pseudo_modeling_side_camera": {
        "ja": "側面カメラ表示を有効化",
        "en": "Enable side camera preset",
    },
    "help_pseudo_modeling_side_camera": {
        "ja": "側面テクスチャを確認しやすい側面視点にカメラを切り替えます。",
        "en": "Switch camera to a side-oriented view for texture inspection.",
    },
    "caption_pseudo_modeling_enabled": {
        "ja": "擬似3Dモデリング有効: 側面テクスチャ面 + 接続ラインを表示中",
        "en": "Pseudo 3D modeling enabled: side texture plane + connector lines.",
    },
    "legend_source_mapped_points": {
        "ja": "主点群",
        "en": "Main point cloud",
    },
    "legend_pseudo_side_texture": {
        "ja": "側面テクスチャ",
        "en": "Side texture",
    },
    "legend_pseudo_side_links": {
        "ja": "接続ライン",
        "en": "Connector lines",
    },
    "chart_depth_points_source_mapped_title": {
        "ja": "元画像色 3D 深度特徴点",
        "en": "Source-color 3D Depth Feature Points",
    },
}


def t(key: str, lang: str, **kwargs: object) -> str:
    if key not in TRANSLATIONS:
        raise KeyError(f"Unknown translation key: {key}")
    if lang not in LANGUAGES:
        raise KeyError(f"Unsupported language: {lang}")
    value = TRANSLATIONS[key].get(lang)
    if value is None:
        raise KeyError(f"Missing translation for key={key} lang={lang}")
    return value.format(**kwargs) if kwargs else value
