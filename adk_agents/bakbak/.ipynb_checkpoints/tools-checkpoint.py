# import io
# import json
# import ast
# import logging
# import base64
# import numpy as np
# import pandas as pd
# import matplotlib
# # サーバー環境でグラフ描画エラーを出さないための設定
# matplotlib.use('Agg')
# import matplotlib.pyplot as plt
# import shap
# from scipy.optimize import minimize

# from google.cloud import aiplatform
# from google.genai import types
# from google.adk.tools import ToolContext

# # プロジェクト情報（ご自身の環境のもの）
# PROJECT_ID = "qwiklabs-asl-00-8534302ca246"
# LOCATION = "us-central1"
# ENDPOINT_ID_LINEAR = "1142366742736011264"
# ENDPOINT_ID_NW = "199495939499491328"
# ENDPOINT_ID_GAUSS = "809557767147749376"

# # Vertex AIの初期化
# aiplatform.init(project=PROJECT_ID, location=LOCATION)

# # =====================================================================
# # 各種予測モデル用ツール
# # =====================================================================
# def predict_linear_model(input_data=None, tool_context: ToolContext = None, **kwargs) -> str:
#     try:
#         raw_data = input_data if input_data else kwargs
#         if isinstance(raw_data, str):
#             try: raw_data = ast.literal_eval(raw_data)
#             except: raw_data = json.loads(raw_data.replace("'", '"'))
#         if tool_context:
#             tool_context.session.state["latest_input_data"] = raw_data
        
#         feature_keys = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']
#         feature_values = []
#         missing_keys = []
        
#         for key in feature_keys:
#             val = raw_data.get(key)
#             if val is None:
#                 missing_keys.append(key)
#             else:
#                 if isinstance(val, list) and len(val) > 0: feature_values.append(val[0])
#                 else: feature_values.append(val)
        
#         if len(missing_keys) > 0:
#             return f"予測を実行できません。以下の変数が不足しています: {missing_keys}。ユーザーにこれらの値を聞いてください。"
                
#         endpoint = aiplatform.Endpoint(ENDPOINT_ID_LINEAR)
#         response = endpoint.predict(instances=[feature_values])
#         return f"線形モデルの計算結果: {response.predictions[0]}"
#     except Exception as e:
#         return f"ツール内部でデータ処理エラーが発生しました: {str(e)}"


# def predict_nw_model(input_data=None, tool_context: ToolContext = None, **kwargs) -> str:
#     # (予測処理のロジックはLinearと同様のため省略せず記載)
#     try:
#         raw_data = input_data if input_data else kwargs
#         if isinstance(raw_data, str):
#             try: raw_data = ast.literal_eval(raw_data)
#             except: raw_data = json.loads(raw_data.replace("'", '"'))
#         if tool_context:
#             tool_context.session.state["latest_input_data"] = raw_data
        
#         feature_keys = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']
#         feature_values = []
#         missing_keys = []
#         for key in feature_keys:
#             val = raw_data.get(key)
#             if val is None: missing_keys.append(key)
#             else:
#                 if isinstance(val, list) and len(val) > 0: feature_values.append(val[0])
#                 else: feature_values.append(val)
                    
#         if len(missing_keys) > 0:
#             return f"予測を実行できません。以下の変数が不足しています: {missing_keys}。ユーザーにこれらの値を聞いてください。"
                
#         endpoint = aiplatform.Endpoint(ENDPOINT_ID_NW)
#         response = endpoint.predict(instances=[feature_values])
#         return f"NWモデルの計算結果: {response.predictions[0]}"
#     except Exception as e:
#         return f"NWツール実行中にエラーが発生しました: {str(e)}"


# def predict_Gauss_model(input_data=None, tool_context: ToolContext = None, **kwargs) -> str:
#     try:
#         raw_data = input_data if input_data else kwargs
#         if isinstance(raw_data, str):
#             try: raw_data = ast.literal_eval(raw_data)
#             except: raw_data = json.loads(raw_data.replace("'", '"'))
#         if tool_context:
#             tool_context.session.state["latest_input_data"] = raw_data
        
#         feature_keys = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']
#         feature_values = []
#         missing_keys = []
#         for key in feature_keys:
#             val = raw_data.get(key)
#             if val is None: missing_keys.append(key)
#             else:
#                 if isinstance(val, list) and len(val) > 0: feature_values.append(val[0])
#                 else: feature_values.append(val)

#         if len(missing_keys) > 0:
#             return f"予測を実行できません。以下の変数が不足しています: {missing_keys}。ユーザーにこれらの値を聞いてください。"
        
#         endpoint = aiplatform.Endpoint(ENDPOINT_ID_GAUSS)
#         response = endpoint.predict(instances=[feature_values])
#         return f"ガウスモデルの計算結果: {response.predictions[0]}"
#     except Exception as e:
#         return f"ツール実行中にエラーが発生しました: {str(e)}"

# def calculate_inverse_features(target_y: float,target_features: list,fixed_values: dict, model_name: str = "nw", variation_ratio: float = 0.3,tool_context: ToolContext = None) -> str:

#     if not fixed_values or len(fixed_values) == 0:
#         if tool_context and "latest_input_data" in tool_context.session.state:
#             fixed_values = tool_context.session.state["latest_input_data"]
#         else:
#             return "エラー: ベースとなる入力データが見つかりません。先に予測計算を行ってください。"

#     import ast
#     import json
#     from scipy.optimize import minimize
#     from google.cloud import aiplatform
    
#     try:
#         # LLMのデータ型対策
#         if isinstance(fixed_values, str):
#             try: fixed_values = ast.literal_eval(fixed_values)
#             except: fixed_values = json.loads(fixed_values.replace("'", '"'))
#         if isinstance(target_features, str):
#             try: target_features = ast.literal_eval(target_features)
#             except: target_features = [target_features]
                
#         endpoints_map = {"linear": ENDPOINT_ID_LINEAR, "nw": ENDPOINT_ID_NW, "gauss": ENDPOINT_ID_GAUSS}
#         target_endpoint_id = endpoints_map.get(model_name.lower(), ENDPOINT_ID_NW)
        
#         aiplatform.init(project=PROJECT_ID, location=LOCATION)
#         endpoint = aiplatform.Endpoint(target_endpoint_id)
        
#         ordered_features = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
#         num_targets = len(target_features)
        
#         x0 = []
#         bounds = []
        
#         for feat in target_features:
#             current_val = float(fixed_values.get(feat, 0.0))
#             x0.append(current_val) # 初期値を現在の値にセット
            
#             # 指定された割合（デフォルト±30%）で上下限を設定
#             lower_bound = current_val * (1.0 - variation_ratio)
#             upper_bound = current_val * (1.0 + variation_ratio)
            
#             # 物理的にマイナスにならないよう下限を0.0で保護
#             lower_bound = max(0.0, lower_bound)
#             bounds.append((lower_bound, upper_bound))
        
#         # 目的関数の定義
#         def objective_multi(x_vals):
#             input_dict = fixed_values.copy()
#             for feat, val in zip(target_features, x_vals):
#                 input_dict[feat] = val
#             input_row = [float(input_dict.get(f, 0.0)) for f in ordered_features]
#             y_pred = endpoint.predict(instances=[input_row]).predictions[0]
#             return (y_pred - target_y) ** 2
            
#         # 最適化の実行
#         res = minimize(objective_multi, x0, bounds=bounds, method='L-BFGS-B')
        
#         # 結果のフォーマット
#         if res.success:
#             result_text = f"【逆算結果 ({model_name.upper()}モデル使用)】\n"
#             result_text += f"目標値 Y={target_y} を達成するための最適化結果:\n"
#             result_text += f"（※探索範囲: 現在値の ±{variation_ratio * 100} %）\n\n"
            
#             final_input = []
#             for f in ordered_features:
#                 if f in target_features:
#                     idx = target_features.index(f)
#                     opt_val = res.x[idx]
#                     current_val = float(fixed_values.get(f, 0.0))
#                     final_input.append(opt_val)
#                     result_text += f" - {f}: {opt_val:.4f} に変更を推奨 (元の値: {current_val})\n"
#                 else:
#                     final_input.append(float(fixed_values.get(f, 0.0)))
                    
#             final_pred = endpoint.predict(instances=[final_input]).predictions[0]
#             result_text += f"\n(この設定時の最終予測値 Y={final_pred:.4f})"
#             return result_text
#         else:
#             return "最適化エラー: 現在の変動範囲(±30%等)の中では、目標値に到達できる組み合わせが見つかりませんでした。別の変数を選ぶか、変動範囲を広げてみてください。"
            
#     except Exception as e:
#         return f"逆算ツールの実行中にエラーが発生しました: {str(e)}"

# # =====================================================================
# # SHAP解析ツール（画像はArtifactへ隔離する）
# # =====================================================================
# async def explain_with_shap(input_data: str, model_name: str, tool_context: ToolContext):
#     logging.basicConfig(level=logging.INFO)
#     logger = logging.getLogger(__name__)
    
#     if tool_context is None:
#         return "エラー: Artifact Service (tool_context) が自動注入されていません。"
    
#     try:
#         raw_data = input_data
#         if isinstance(raw_data, str):
#             try: raw_data = ast.literal_eval(raw_data)
#             except: raw_data = json.loads(raw_data.replace("'", '"'))

#         ordered_features = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
#         input_row = [float(raw_data.get(f, 0.0)) for f in ordered_features]
#         input_array = np.array([input_row])

#         endpoints_map = {"linear": ENDPOINT_ID_LINEAR, "nw": ENDPOINT_ID_NW, "gauss": ENDPOINT_ID_GAUSS}
#         target_endpoint_id = endpoints_map.get(model_name.lower(), ENDPOINT_ID_NW)
#         endpoint = aiplatform.Endpoint(target_endpoint_id)

#         def predict_func(X):
#             instances = X.tolist()
#             response = endpoint.predict(instances=instances)
#             return np.array(response.predictions)

#         # 背景データの取得
#         file_path = "gs://qwiklabs-asl-00-8534302ca246-data/ENB2012_data.xlsx"
#         df_raw = pd.read_excel(file_path)
#         background_summary = shap.kmeans(df_raw[ordered_features], 5)

#         # SHAP値の計算
#         explainer = shap.KernelExplainer(predict_func, background_summary)
#         shap_values = explainer.shap_values(input_array, nsamples=20)

#         expected_val = explainer.expected_value
#         if isinstance(expected_val, (list, np.ndarray)): expected_val = expected_val[0]
#         current_shap_values = shap_values[0] if isinstance(shap_values, list) else shap_values
#         vals = current_shap_values[0] if current_shap_values.ndim > 1 else current_shap_values

#         exp = shap.Explanation(
#             values=vals,
#             base_values=expected_val,
#             data=input_array[0],
#             feature_names=ordered_features
#         )        

#         # グラフの作成とバッファへの保存
#         plt.figure(figsize=(8, 5))
#         shap.plots.waterfall(exp, show=False)
#         buf = io.BytesIO()
#         plt.savefig(buf, format='png', bbox_inches='tight')
#         plt.close()
        
#         image_bytes = buf.getvalue()
#         artifact_part = types.Part(
#             inline_data=types.Blob(data=image_bytes, mime_type='image/png')
#         )
#         await tool_context.save_artifact("shap_waterfall.png", artifact_part)

#         # LLMに返すのは、整理された数値データとテキストのみ
#         shap_summary = {k: round(float(v), 4) for k, v in zip(ordered_features, vals.tolist())}
    
#         tool_context.session.state["latest_shap_data"] = shap_summary

#         numerical_report = (
#             f"SHAP解析が完了しました。\n"
#             f"※ウォーターフォールグラフはシステム内部（Artifact）に 'shap_waterfall.png' として保存されました。\n"
#             f"※解析データはセッションに保存されたため、専門家エージェントによる考察が可能です。"
#         )

#         return numerical_report

#     except Exception as e:
#         return f"SHAP解析中にエラーが発生しました: {str(e)}"

# # def read_shap_from_context(tool_context: ToolContext) -> str:
# #     """専門家エージェントが、保存されているSHAPデータを読み取るためのツール"""
# #     shap_data = tool_context.session.state.get("latest_shap_data")
# #     if not shap_data:
# #         return "現在、セッションに解析済みのSHAPデータは保存されていません。先にSHAP解析を実行するようユーザーに伝えてください。"
# #     return f"最新のSHAP解析データ: {shap_data}"


# # ▼START
# # =====================================================================
# # SHAP解析結果と専門知見を統合するツール
# # =====================================================================

# # 1. EnergyPlusリファレンスに基づく専門知見の定義 
# feature_domain_knowledge = {
#     "X1": {
#         "jp_name": "相対コンパクトさ", 
#         "keywords": [
#             "建物の形状係数", "熱損失のしやすさ", "エネルギー効率", 
#             "ゾーン熱収支 (Zone Heat Balance)", "熱容量モデル (Thermal Capacitance)"
#             "EnergyPlusのシミュレーションの核となるゾーン熱収支は、空気の対流、表面からの熱移動、すき間風（Infiltration）、およびシステムからの出力が、ゾーン内の蓄熱量の変化と等しくなるように定式化されています[1]。これらは予測・修正（Predictor-Corrector）アルゴリズムを用いて、建物・システム・プラントの各要素を統合的かつ同時に解きます[2, 3]。「Zone Sensible Heat Capacity Multiplier（ゾーン顕熱容量乗数）」は、ゾーン内の空気だけでなく、空気と熱平衡にある家具などの内部熱質量の効果を考慮するためのものです[4-6]。この乗数を1.0より大きく設定することで、空気の熱容量を人工的に増やし、温度変化を緩やかにしてシミュレーションの数値的安定性を高めることができます。計算アルゴリズムには、オイラー法や後退差分法、さらに打ち切り誤差のない解析的解法（AnalyticalSolution）などが用意されています"
#         ],
#     },
#     "X2": {
#         "jp_name": "表面積", 
#         "keywords": [
#             "外気との接触面積", "外皮からの熱移動", "日射受熱面積", 
#             "外部表面熱収支 (Outside Surface Heat Balance)", "対流熱伝達係数"
#             "外部表面では、吸収される短波日射、環境との長波放射交換、外気との対流、および壁体内部への熱伝導が完全にバランスするように計算されます[8]。外気との対流熱伝達係数（hc,ext）の算出には、表面の粗さと風速に基づく「SimpleCombined」モデルのほか、強制対流と自然対流を分けて計算する「TARP」モデルや、非常に滑らかな垂直面（ガラスなど）に適用される「MoWiTT」モデルなどが使用されます[9-13]。さらに詳細な「AdaptiveConvectionAlgorithm（適応型対流アルゴリズム）」では、風向や熱流の方向に応じて建物の表面を異なるカテゴリに分類し、最適な対流方程式を動的に選択します[14, 15]。"
#         ],
#     },
#     "X3": {
#         "jp_name": "壁面積", 
#         "keywords": [
#             "壁面からの熱伝導", "断熱対象の広さ", "外壁の日射吸収", 
#             "CTF（伝達関数法）", "壁体熱伝導計算モデル"
#             "壁体からの熱伝導は、主に「状態空間法（State Space Method）」を用いて算出された伝達関数（CTF）によって計算されます[16]。この手法は、壁内部の温度をすべて計算・保持することなく、一定の係数を用いて現在の熱流束を求めるため、多層構造の壁でも非常に計算効率が高いのが特徴です[17, 18]。相変化材料（PCM）や、温度によって熱伝導率が変化するような高度な建材をシミュレーションする場合は、CTFの代わりにCondFD（Conduction Finite Difference）アルゴリズムが使用されます[19]。このモデルでは、クランク・ニコルソン法や完全陰解法を用いて材料内部の温度分布を計算し、PCMのヒステリシス（融解・凝固時のエンタルピー変化）を正確に評価します[20, 21]。"
#         ],
#     },
#     "X4": {
#         "jp_name": "屋根面積", 
#         "keywords": [
#             "屋根からの日射熱", "天井からの放熱", "夏場の冷房負荷要因", 
#             "天空長波放射 (Sky Long-wave Radiation)", "短波日射吸収"
#             "外壁や屋根は、天空、地面、周辺の障害物との間で長波放射（熱放射）を交換します[22]。この計算にはシュテファン＝ボルツマンの法則と形態係数（View Factor）が用いられ、各表面の温度と放射率に基づいて線形化された放射熱伝達係数が適用されます[23, 24]。天空からの散乱日射は、Perezらの経験的モデルに基づいて、①全天の等方性分布、②太陽の周りの明るさ（Circumsolar brightening）、③地平線付近の明るさ（Horizon brightening）の3つの成分を重ね合わせて詳細にモデル化されます[25, 26]。"
#         ],
#     },
#     "X5": {
#         "jp_name": "建物高さ", 
#         "keywords": [
#             "階数（平屋か2階建てか）", "空間容積と空調効率", "煙突効果・自然換気", 
#             "高度による風速変化 (Wind Speed Profile)", "浸入・換気量計算"
#             "外部の局所風速は、気象観測所のデータを基準に、周辺の地形の粗さ（海、都市、森など）や境界層厚さを考慮し、建物の表面やゾーンの重心高さに合わせて補正計算されます[27-30]。すき間風（Infiltration）の計算には、風速と温度差で設計風量を補正する「Design Flow Rate」モデル、ShermanとGrimsrudによる「有効漏隙面積（Effective Leakage Area）」モデル、そしてWalkerとWilsonによるさらに高度な「Flow Coefficient（AIM-2）」モデルの3種類が用意されています[31, 32]。"
#         ],
#     },
#     "X6": {
#         "jp_name": "方位", 
#         "keywords": [
#             "日当たり・日射角度", "季節ごとの太陽軌道", "採光と遮蔽効果", 
#             "太陽位置 (Solar Position)", "表面反射計算"
#             "各タイムステップの太陽高度と方位角は、その年の日数や均時差、緯度経度から計算されます[33, 34]。周辺の建物や地面から反射して建物に入射する日射も考慮されます（レイトレーシング法）[35]。外壁のような不透明な表面からの反射は拡散反射（Diffuse reflection）として扱われ、窓ガラスからの反射は鏡面反射（Specular reflection）として扱われます[36]。これにより、周囲の環境や方位に応じた日射の偏りが厳密に評価されます[35-37]。"
#         ],
#     },
#     "X7": {
#         "jp_name": "窓面積比", 
#         "keywords": [
#             "窓からの日射熱侵入", "窓からの熱損失", "温室効果", 
#             "窓熱収支 (Window Heat Balance)", "光学的性能モデル"
#             "窓の計算では、N層のガラスに対して2N個の表面熱収支方程式を解き、各ガラス面の温度を決定します[38]。透過率や前面・背面反射率などの光学特性は、波長ごとのデータ（スペクトルデータ）を積分して求められるか、入射角に応じた関数として計算されます[39-41]。U値（熱貫流率）とSHGC（日射熱取得率）しか分からない場合のために、これらを「同等の単層窓」に変換して計算する簡易モデルも用意されており、SHGCやU値に基づいて透過率や反射率を逆算します[42-44]。"
#         ],
       
#     },
#     "X8": {
#         "jp_name": "窓配置分布", 
#         "keywords": [
#             "日射の空間バランス", "通風・換気経路", "方位別の熱負荷の偏り", 
#             "室内日射分布 (Interior Solar Distribution)", "昼光利用シミュレーション" 
#             "「FullInteriorAndExterior」オプションを使用すると、窓から入った直達日射が室内のどの表面にどれだけ当たるかを、窓の形状や太陽位置を基に投影して計算します[45]。SplitFlux法を用いた昼光計算が行われます[46]。窓からの直接光と、壁・床・天井で反射した間接光の寄与を計算して「昼光率（Daylight factor）」を求め、設定された照度（ルクス）を満たすように人工照明の電力を自動的に削減する制御をシミュレーションします[47, 48]。グレア（まぶしさ）が許容値を超えた場合には、自動的にブラインドなどの日よけを閉じる制御も組み込まれています[49]。"
#         ],
#     }
# }
# # async def read_shap_from_context(tool_context: ToolContext) -> str:
# def read_shap_from_context(tool_context: ToolContext) -> str:
#     """
#     セッションから最新のSHAP解析結果を取得し、
#     建築環境工学の専門知見を交えた詳細な考察レポートを生成します。 
#     """
#     try:
#         # セッションからSHAPデータを取得
#         shap_data = tool_context.session.state.get("latest_shap_data")
#         if not shap_data:
#             return "解析履歴が見つかりません。先にSHAP解析を実行してください。"

#         # 数値順（影響度順）に並び替え
#         sorted_shap = sorted(shap_data.items(), key=lambda x: abs(x[1]), reverse=True)

#         report_lines = ["### 【専門知見に基づくSHAP解析考察レポート】\n"]
#         report_lines.append("最新の予測結果に対し、影響が大きかった因子とその工学的背景は以下の通りです：\n")

#         for feat_id, val in sorted_shap:
#             knowledge = FEATURE_KNOWLEDGE.get(feat_id, {"name": "不明な変数", "keywords": []})
#             effect_dir = "上昇 📈" if val > 0 else "低下 📉"
#             keywords_str = "、".join(knowledge["keywords"])

#             # 因子ごとの詳細な説明を構成 
#             report_lines.append(
#                 f"- **{feat_id} ({knowledge['name']})**: 寄与度 {val:.4f} ({effect_dir})\n"
#                 f"  - **工学的考察**: この因子の変化は、EnergyPlusの計算モデルにおいて「{keywords_str}」に関連しています。 "
#                 f"このパターンの影響度は、建物全体の熱収支や環境負荷のバランスにおいて重要な役割を果たしています。\n"
#             )

#         # 最も影響が大きかった因子に基づく総括
#         top_feat = sorted_shap[0][0]
#         report_lines.append(f"\n**結論**: 今回の予測において最も支配的だったのは **{top_feat}** でした。")
#         report_lines.append("この因子の物理的特性が、現在のエネルギー負荷設計における主要な改善ポイント、あるいは特徴的な現象を示唆しています。")

#         return "\n".join(report_lines)

#     except Exception as e:
#         return f"レポートの生成中にエラーが発生しました: {str(e)}"

# # ▲END

# tools_commented.py
# ============================================================
# このファイルは、ADK エージェントから呼び出される「実計算ツール群」です。
#
# 主な機能:
# 1. Vertex AI Endpoint を叩く予測ツール
#    - predict_linear_model
#    - predict_nw_model
#    - predict_Gauss_model
#
# 2. 目標Yから入力Xを逆算する最適化ツール
#    - calculate_inverse_features
#
# 3. SHAP解析と結果保存
#    - explain_with_shap
#    - read_shap_from_context
#
# 重要な設計:
# - ツール間の情報連携は主に tool_context.session.state を使う
# - 例:
#     latest_input_data : 直前の予測入力
#     latest_shap_data  : 直前のSHAP解析結果
#
# 注意:
# - このコメント版は「理解しやすさ」重視で注釈を厚くしています
# - 基本的に元コードの処理構造は維持しています
# ============================================================

import io
import json
import ast
import logging
import base64
import numpy as np
import pandas as pd
import matplotlib

# サーバー環境でグラフ描画エラーを出さないための設定
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from scipy.optimize import minimize

from google.cloud import aiplatform
from google.genai import types
from google.adk.tools import ToolContext


# ------------------------------------------------------------
# Vertex AI / Endpoint 設定
# ------------------------------------------------------------
# ここで指定した Endpoint に対して predict() を実行します。
#
# ENDPOINT_ID_LINEAR : 線形モデル用
# ENDPOINT_ID_NW     : NWモデル用
# ENDPOINT_ID_GAUSS  : ガウスモデル用
# ------------------------------------------------------------
PROJECT_ID = "qwiklabs-asl-00-8534302ca246"
LOCATION = "us-central1"
ENDPOINT_ID_LINEAR = "1142366742736011264"
ENDPOINT_ID_NW = "199495939499491328"
ENDPOINT_ID_GAUSS = "809557767147749376"

# Vertex AIの初期化
# 以後の aiplatform.Endpoint(...) 呼び出しに必要です。
aiplatform.init(project=PROJECT_ID, location=LOCATION)


# =====================================================================
# 各種予測モデル用ツール
# =====================================================================
# これら3関数はほぼ同じ構造です。
# 違うのは「どの Endpoint を使うか」だけです。
#
# 共通の流れ:
# 1. input_data または kwargs から入力辞書を受け取る
# 2. 文字列で来た場合は dict にパースする
# 3. tool_context.session.state["latest_input_data"] に保存する
# 4. X1〜X8 の順番で配列を作る
# 5. Vertex AI Endpoint に predict を投げる
# 6. 結果を自然言語テキストとして返す
#
# session.state に保存する理由:
# - 後続の calculate_inverse_features() が「直前の入力」を引き継ぐため
# - SHAP解析で同じ入力を再利用する設計にも応用できる
# =====================================================================

def predict_linear_model(input_data=None, tool_context: ToolContext = None, **kwargs) -> str:
    """
    線形モデル Endpoint を用いて予測を実行するツール。

    Parameters
    ----------
    input_data : dict | str | None
        予測に使う入力データ。
        期待形は {"X1": 0.62, ..., "X8": 3} のような辞書。
        文字列で来た場合は ast/json で辞書へ変換を試みる。
    tool_context : ToolContext | None
        ADK が自動注入するコンテキスト。
        session.state に latest_input_data を保存するために使う。
    **kwargs : dict
        input_data が明示されない場合の代替入力。

    Returns
    -------
    str
        予測成功時: 「線形モデルの計算結果: ...」
        入力不足時: 不足変数を示すメッセージ
        例外時    : エラーメッセージ
    """
    try:
        # input_data があればそれを優先し、無ければ kwargs を入力として使う
        raw_data = input_data if input_data else kwargs

        # LLM から文字列で渡されるケースに備えて辞書へ変換
        if isinstance(raw_data, str):
            try:
                raw_data = ast.literal_eval(raw_data)
            except:
                raw_data = json.loads(raw_data.replace("'", '"'))

        # 後続ツールのために直前入力をセッションへ保存
        if tool_context:
            tool_context.session.state["latest_input_data"] = raw_data

        # モデルに渡す特徴量の順番を固定
        feature_keys = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']
        feature_values = []
        missing_keys = []

        # X1〜X8 を順番に抽出
        for key in feature_keys:
            val = raw_data.get(key)
            if val is None:
                missing_keys.append(key)
            else:
                # 値が [0.62] のような list で来た場合は先頭を使う
                if isinstance(val, list) and len(val) > 0:
                    feature_values.append(val[0])
                else:
                    feature_values.append(val)

        # 必要特徴量が足りない場合は予測せず終了
        if len(missing_keys) > 0:
            return f"予測を実行できません。以下の変数が不足しています: {missing_keys}。ユーザーにこれらの値を聞いてください。"

        # 線形モデル Endpoint へ推論リクエスト送信
        endpoint = aiplatform.Endpoint(ENDPOINT_ID_LINEAR)
        response = endpoint.predict(instances=[feature_values])

        # response.predictions[0] に予測値が入る想定
        return f"線形モデルの計算結果: {response.predictions[0]}"
    except Exception as e:
        return f"ツール内部でデータ処理エラーが発生しました: {str(e)}"



def predict_nw_model(input_data=None, tool_context: ToolContext = None, **kwargs) -> str:
    """
    NWモデル Endpoint を用いて予測を実行するツール。

    Parameters
    ----------
    input_data : dict | str | None
        予測に使う入力データ。
    tool_context : ToolContext | None
        セッション state に latest_input_data を保存するために使う。
    **kwargs : dict
        input_data が省略された場合の代替入力。

    Returns
    -------
    str
        予測結果、または不足項目/エラーメッセージ。
    """
    # (予測処理のロジックはLinearと同様のため省略せず記載)
    try:
        raw_data = input_data if input_data else kwargs
        if isinstance(raw_data, str):
            try:
                raw_data = ast.literal_eval(raw_data)
            except:
                raw_data = json.loads(raw_data.replace("'", '"'))
        if tool_context:
            tool_context.session.state["latest_input_data"] = raw_data

        feature_keys = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']
        feature_values = []
        missing_keys = []
        for key in feature_keys:
            val = raw_data.get(key)
            if val is None:
                missing_keys.append(key)
            else:
                if isinstance(val, list) and len(val) > 0:
                    feature_values.append(val[0])
                else:
                    feature_values.append(val)

        if len(missing_keys) > 0:
            return f"予測を実行できません。以下の変数が不足しています: {missing_keys}。ユーザーにこれらの値を聞いてください。"

        endpoint = aiplatform.Endpoint(ENDPOINT_ID_NW)
        response = endpoint.predict(instances=[feature_values])
        return f"NWモデルの計算結果: {response.predictions[0]}"
    except Exception as e:
        return f"NWツール実行中にエラーが発生しました: {str(e)}"



def predict_Gauss_model(input_data=None, tool_context: ToolContext = None, **kwargs) -> str:
    """
    ガウスモデル Endpoint を用いて予測を実行するツール。

    Parameters
    ----------
    input_data : dict | str | None
        予測に使う入力データ。
    tool_context : ToolContext | None
        セッション state に latest_input_data を保存するために使う。
    **kwargs : dict
        input_data が省略された場合の代替入力。

    Returns
    -------
    str
        予測結果、または不足項目/エラーメッセージ。
    """
    try:
        raw_data = input_data if input_data else kwargs
        if isinstance(raw_data, str):
            try:
                raw_data = ast.literal_eval(raw_data)
            except:
                raw_data = json.loads(raw_data.replace("'", '"'))
        if tool_context:
            tool_context.session.state["latest_input_data"] = raw_data

        feature_keys = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8']
        feature_values = []
        missing_keys = []
        for key in feature_keys:
            val = raw_data.get(key)
            if val is None:
                missing_keys.append(key)
            else:
                if isinstance(val, list) and len(val) > 0:
                    feature_values.append(val[0])
                else:
                    feature_values.append(val)

        if len(missing_keys) > 0:
            return f"予測を実行できません。以下の変数が不足しています: {missing_keys}。ユーザーにこれらの値を聞いてください。"

        endpoint = aiplatform.Endpoint(ENDPOINT_ID_GAUSS)
        response = endpoint.predict(instances=[feature_values])
        return f"ガウスモデルの計算結果: {response.predictions[0]}"
    except Exception as e:
        return f"ツール実行中にエラーが発生しました: {str(e)}"



def calculate_inverse_features(
    target_y: float,
    target_features: list,
    fixed_values: dict,
    model_name: str = "nw",
    variation_ratio: float = 0.3,
    tool_context: ToolContext = None
) -> str:
    """
    目標予測値 target_y を達成するために、指定特徴量 target_features の値を最適化で逆算する。

    Parameters
    ----------
    target_y : float
        目標とする予測値（Y）。
    target_features : list | str
        調整対象の特徴量名リスト。例: ["X1", "X3"]
        LLM都合で文字列で来ることもあるため、内部で補正する。
    fixed_values : dict | str
        ベースとなる入力値辞書。
        空辞書 {} の場合は tool_context.session.state["latest_input_data"] から取得する設計。
    model_name : str, default "nw"
        逆算時に使う予測モデル名。"linear" / "nw" / "gauss" を想定。
    variation_ratio : float, default 0.3
        各 target_feature を、元の値の ±何割の範囲で動かすか。
        例: 0.3 なら ±30%。
    tool_context : ToolContext | None
        セッション状態から latest_input_data を読むために使う。

    Returns
    -------
    str
        最適化成功時: 変更推奨値と最終予測値を含む説明文
        失敗時      : 到達不能または実行エラーメッセージ

    補足
    ----
    この関数の中心は scipy.optimize.minimize() です。
    目的関数は
        (予測値 - target_y)^2
    で、これを最小にする target_features の値を探索します。
    """

    # fixed_values が空の場合、直前の予測入力をセッションから引き継ぐ
    if not fixed_values or len(fixed_values) == 0:
        if tool_context and "latest_input_data" in tool_context.session.state:
            fixed_values = tool_context.session.state["latest_input_data"]
        else:
            return "エラー: ベースとなる入力データが見つかりません。先に予測計算を行ってください。"

    import ast
    import json
    from scipy.optimize import minimize
    from google.cloud import aiplatform

    try:
        # 文字列入力を辞書/リストへ補正
        if isinstance(fixed_values, str):
            try:
                fixed_values = ast.literal_eval(fixed_values)
            except:
                fixed_values = json.loads(fixed_values.replace("'", '"'))

        if isinstance(target_features, str):
            try:
                target_features = ast.literal_eval(target_features)
            except:
                target_features = [target_features]

        # モデル名から Endpoint ID を選択
        endpoints_map = {
            "linear": ENDPOINT_ID_LINEAR,
            "nw": ENDPOINT_ID_NW,
            "gauss": ENDPOINT_ID_GAUSS
        }
        target_endpoint_id = endpoints_map.get(model_name.lower(), ENDPOINT_ID_NW)

        # 念のため再初期化
        aiplatform.init(project=PROJECT_ID, location=LOCATION)
        endpoint = aiplatform.Endpoint(target_endpoint_id)

        # 入力順をモデル学習時と合わせるために固定順序を使う
        ordered_features = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
        num_targets = len(target_features)

        # x0     : 最適化の初期値
        # bounds : 各変数の上下限
        x0 = []
        bounds = []

        for feat in target_features:
            current_val = float(fixed_values.get(feat, 0.0))
            x0.append(current_val)  # 最適化の開始点 = 現在値

            # 現在値の ±variation_ratio を探索範囲とする
            lower_bound = current_val * (1.0 - variation_ratio)
            upper_bound = current_val * (1.0 + variation_ratio)

            # 下限は物理的に負値にならないよう保護
            lower_bound = max(0.0, lower_bound)
            bounds.append((lower_bound, upper_bound))

        # --------------------------------------------------------
        # 目的関数
        # --------------------------------------------------------
        # x_vals で指定された target_features の値を fixed_values に反映し、
        # Endpoint で予測した y_pred と target_y の二乗誤差を返す。
        # minimize() はこの値を最小化する。
        # --------------------------------------------------------
        def objective_multi(x_vals):
            input_dict = fixed_values.copy()
            for feat, val in zip(target_features, x_vals):
                input_dict[feat] = val

            # 未指定項目は 0.0 で補完している点に注意
            input_row = [float(input_dict.get(f, 0.0)) for f in ordered_features]
            y_pred = endpoint.predict(instances=[input_row]).predictions[0]
            return (y_pred - target_y) ** 2

        # 最適化実行
        res = minimize(objective_multi, x0, bounds=bounds, method='L-BFGS-B')

        # 結果整形
        if res.success:
            result_text = f"【逆算結果 ({model_name.upper()}モデル使用)】\n"
            result_text += f"目標値 Y={target_y} を達成するための最適化結果:\n"
            result_text += f"（※探索範囲: 現在値の ±{variation_ratio * 100} %）\n\n"

            final_input = []
            for f in ordered_features:
                if f in target_features:
                    idx = target_features.index(f)
                    opt_val = res.x[idx]
                    current_val = float(fixed_values.get(f, 0.0))
                    final_input.append(opt_val)
                    result_text += f" - {f}: {opt_val:.4f} に変更を推奨 (元の値: {current_val})\n"
                else:
                    final_input.append(float(fixed_values.get(f, 0.0)))

            final_pred = endpoint.predict(instances=[final_input]).predictions[0]
            result_text += f"\n(この設定時の最終予測値 Y={final_pred:.4f})"
            return result_text
        else:
            return "最適化エラー: 現在の変動範囲(±30%等)の中では、目標値に到達できる組み合わせが見つかりませんでした。別の変数を選ぶか、変動範囲を広げてみてください。"

    except Exception as e:
        return f"逆算ツールの実行中にエラーが発生しました: {str(e)}"


# =====================================================================
# SHAP解析ツール（画像はArtifactへ隔離する）
# =====================================================================
async def explain_with_shap(input_data: str, model_name: str, tool_context: ToolContext):
    """
    指定入力と指定モデルに対して SHAP 解析を行う。

    Parameters
    ----------
    input_data : str | dict
        SHAP解析対象の入力データ。
        想定は {"X1": ..., ..., "X8": ...} 形式。
    model_name : str
        解析対象モデル名。"linear" / "nw" / "gauss" を想定。
    tool_context : ToolContext
        Artifact 保存と session.state 更新に必須。

    Returns
    -------
    str
        SHAP解析完了メッセージ。
        数値サマリは session.state["latest_shap_data"] に保存し、
        画像は Artifact として保存する。

    処理概要
    --------
    1. 入力データを整形
    2. 指定モデルの予測関数 predict_func を定義
    3. 背景データを Excel から取得
    4. KernelExplainer で SHAP 値を計算
    5. ウォーターフォール図を PNG 保存
    6. SHAP 数値を session.state に保存
    """
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)

    if tool_context is None:
        return "エラー: Artifact Service (tool_context) が自動注入されていません。"

    try:
        raw_data = input_data
        if isinstance(raw_data, str):
            try:
                raw_data = ast.literal_eval(raw_data)
            except:
                raw_data = json.loads(raw_data.replace("'", '"'))

        ordered_features = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
        input_row = [float(raw_data.get(f, 0.0)) for f in ordered_features]
        input_array = np.array([input_row])

        # モデル名から解析対象 Endpoint を選ぶ
        endpoints_map = {
            "linear": ENDPOINT_ID_LINEAR,
            "nw": ENDPOINT_ID_NW,
            "gauss": ENDPOINT_ID_GAUSS
        }
        target_endpoint_id = endpoints_map.get(model_name.lower(), ENDPOINT_ID_NW)
        endpoint = aiplatform.Endpoint(target_endpoint_id)

        # SHAP explainer が呼ぶ予測関数
        def predict_func(X):
            instances = X.tolist()
            response = endpoint.predict(instances=instances)
            return np.array(response.predictions)

        # 背景データの取得
        # shap.kmeans() で代表点を作って計算コストを抑えている
        file_path = "gs://qwiklabs-asl-00-8534302ca246-data/ENB2012_data.xlsx"
        df_raw = pd.read_excel(file_path)
        background_summary = shap.kmeans(df_raw[ordered_features], 5)

        # SHAP値の計算
        explainer = shap.KernelExplainer(predict_func, background_summary)
        shap_values = explainer.shap_values(input_array, nsamples=20)

        # expected_value と shap_values の形を整える
        expected_val = explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            expected_val = expected_val[0]

        current_shap_values = shap_values[0] if isinstance(shap_values, list) else shap_values
        vals = current_shap_values[0] if current_shap_values.ndim > 1 else current_shap_values

        exp = shap.Explanation(
            values=vals,
            base_values=expected_val,
            data=input_array[0],
            feature_names=ordered_features
        )

        # グラフ作成 → BytesIO へ保存
        plt.figure(figsize=(8, 5))
        shap.plots.waterfall(exp, show=False)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight')
        plt.close()

        image_bytes = buf.getvalue()
        artifact_part = types.Part(
            inline_data=types.Blob(data=image_bytes, mime_type='image/png')
        )

        # Artifact 保存
        await tool_context.save_artifact("shap_waterfall.png", artifact_part)

        # LLM に見せるための数値サマリをセッションへ保存
        shap_summary = {k: round(float(v), 4) for k, v in zip(ordered_features, vals.tolist())}
        tool_context.session.state["latest_shap_data"] = shap_summary

        numerical_report = (
            f"SHAP解析が完了しました。\n"
            f"※ウォーターフォールグラフはシステム内部（Artifact）に 'shap_waterfall.png' として保存されました。\n"
            f"※解析データはセッションに保存されたため、専門家エージェントによる考察が可能です。"
        )

        return numerical_report

    except Exception as e:
        return f"SHAP解析中にエラーが発生しました: {str(e)}"


# def read_shap_from_context(tool_context: ToolContext) -> str:
#     """専門家エージェントが、保存されているSHAPデータを読み取るためのツール"""
#     shap_data = tool_context.session.state.get("latest_shap_data")
#     if not shap_data:
#         return "現在、セッションに解析済みのSHAPデータは保存されていません。先にSHAP解析を実行するようユーザーに伝えてください。"
#     return f"最新のSHAP解析データ: {shap_data}"


# ▼START
# =====================================================================
# SHAP解析結果と専門知見を統合するツール
# =====================================================================

# 1. EnergyPlusリファレンスに基づく専門知見の定義
# ------------------------------------------------------------
# 役割:
#   SHAP の各特徴量 X1〜X8 に対して、
#   「それが建築・熱環境の観点で何を意味するか」を辞書として保持する
#
# 使い方:
#   read_shap_from_context() 内で、特徴量ごとの説明文生成に使用する
#
# 形式:
#   feature_domain_knowledge["X1"] = {
#       "jp_name": "相対コンパクトさ",
#       "keywords": [...]
#   }
# ------------------------------------------------------------
feature_domain_knowledge = {
    "X1": {
        "jp_name": "相対コンパクトさ",
        "keywords": [
            "建物の形状係数", "熱損失のしやすさ", "エネルギー効率",
            "ゾーン熱収支 (Zone Heat Balance)", "熱容量モデル (Thermal Capacitance)"
            "EnergyPlusのシミュレーションの核となるゾーン熱収支は、空気の対流、表面からの熱移動、すき間風（Infiltration）、およびシステムからの出力が、ゾーン内の蓄熱量の変化と等しくなるように定式化されています[1]。これらは予測・修正（Predictor-Corrector）アルゴリズムを用いて、建物・システム・プラントの各要素を統合的かつ同時に解きます[2, 3]。「Zone Sensible Heat Capacity Multiplier（ゾーン顕熱容量乗数）」は、ゾーン内の空気だけでなく、空気と熱平衡にある家具などの内部熱質量の効果を考慮するためのものです[4-6]。この乗数を1.0より大きく設定することで、空気の熱容量を人工的に増やし、温度変化を緩やかにしてシミュレーションの数値的安定性を高めることができます。計算アルゴリズムには、オイラー法や後退差分法、さらに打ち切り誤差のない解析的解法（AnalyticalSolution）などが用意されています"
        ],
    },
    "X2": {
        "jp_name": "表面積",
        "keywords": [
            "外気との接触面積", "外皮からの熱移動", "日射受熱面積",
            "外部表面熱収支 (Outside Surface Heat Balance)", "対流熱伝達係数"
            "外部表面では、吸収される短波日射、環境との長波放射交換、外気との対流、および壁体内部への熱伝導が完全にバランスするように計算されます[8]。外気との対流熱伝達係数（hc,ext）の算出には、表面の粗さと風速に基づく「SimpleCombined」モデルのほか、強制対流と自然対流を分けて計算する「TARP」モデルや、非常に滑らかな垂直面（ガラスなど）に適用される「MoWiTT」モデルなどが使用されます[9-13]。さらに詳細な「AdaptiveConvectionAlgorithm（適応型対流アルゴリズム）」では、風向や熱流の方向に応じて建物の表面を異なるカテゴリに分類し、最適な対流方程式を動的に選択します[14, 15]。"
        ],
    },
    "X3": {
        "jp_name": "壁面積",
        "keywords": [
            "壁面からの熱伝導", "断熱対象の広さ", "外壁の日射吸収",
            "CTF（伝達関数法）", "壁体熱伝導計算モデル"
            "壁体からの熱伝導は、主に「状態空間法（State Space Method）」を用いて算出された伝達関数（CTF）によって計算されます[16]。この手法は、壁内部の温度をすべて計算・保持することなく、一定の係数を用いて現在の熱流束を求めるため、多層構造の壁でも非常に計算効率が高いのが特徴です[17, 18]。相変化材料（PCM）や、温度によって熱伝導率が変化するような高度な建材をシミュレーションする場合は、CTFの代わりにCondFD（Conduction Finite Difference）アルゴリズムが使用されます[19]。このモデルでは、クランク・ニコルソン法や完全陰解法を用いて材料内部の温度分布を計算し、PCMのヒステリシス（融解・凝固時のエンタルピー変化）を正確に評価します[20, 21]。"
        ],
    },
    "X4": {
        "jp_name": "屋根面積",
        "keywords": [
            "屋根からの日射熱", "天井からの放熱", "夏場の冷房負荷要因",
            "天空長波放射 (Sky Long-wave Radiation)", "短波日射吸収"
            "外壁や屋根は、天空、地面、周辺の障害物との間で長波放射（熱放射）を交換します[22]。この計算にはシュテファン＝ボルツマンの法則と形態係数（View Factor）が用いられ、各表面の温度と放射率に基づいて線形化された放射熱伝達係数が適用されます[23, 24]。天空からの散乱日射は、Perezらの経験的モデルに基づいて、①全天の等方性分布、②太陽の周りの明るさ（Circumsolar brightening）、③地平線付近の明るさ（Horizon brightening）の3つの成分を重ね合わせて詳細にモデル化されます[25, 26]。"
        ],
    },
    "X5": {
        "jp_name": "建物高さ",
        "keywords": [
            "階数（平屋か2階建てか）", "空間容積と空調効率", "煙突効果・自然換気",
            "高度による風速変化 (Wind Speed Profile)", "浸入・換気量計算"
            "外部の局所風速は、気象観測所のデータを基準に、周辺の地形の粗さ（海、都市、森など）や境界層厚さを考慮し、建物の表面やゾーンの重心高さに合わせて補正計算されます[27-30]。すき間風（Infiltration）の計算には、風速と温度差で設計風量を補正する「Design Flow Rate」モデル、ShermanとGrimsrudによる「有効漏隙面積（Effective Leakage Area）」モデル、そしてWalkerとWilsonによるさらに高度な「Flow Coefficient（AIM-2）」モデルの3種類が用意されています[31, 32]。"
        ],
    },
    "X6": {
        "jp_name": "方位",
        "keywords": [
            "日当たり・日射角度", "季節ごとの太陽軌道", "採光と遮蔽効果",
            "太陽位置 (Solar Position)", "表面反射計算"
            "各タイムステップの太陽高度と方位角は、その年の日数や均時差、緯度経度から計算されます[33, 34]。周辺の建物や地面から反射して建物に入射する日射も考慮されます（レイトレーシング法）[35]。外壁のような不透明な表面からの反射は拡散反射（Diffuse reflection）として扱われ、窓ガラスからの反射は鏡面反射（Specular reflection）として扱われます[36]。これにより、周囲の環境や方位に応じた日射の偏りが厳密に評価されます[35-37]。"
        ],
    },
    "X7": {
        "jp_name": "窓面積比",
        "keywords": [
            "窓からの日射熱侵入", "窓からの熱損失", "温室効果",
            "窓熱収支 (Window Heat Balance)", "光学的性能モデル"
            "窓の計算では、N層のガラスに対して2N個の表面熱収支方程式を解き、各ガラス面の温度を決定します[38]。透過率や前面・背面反射率などの光学特性は、波長ごとのデータ（スペクトルデータ）を積分して求められるか、入射角に応じた関数として計算されます[39-41]。U値（熱貫流率）とSHGC（日射熱取得率）しか分からない場合のために、これらを「同等の単層窓」に変換して計算する簡易モデルも用意されており、SHGCやU値に基づいて透過率や反射率を逆算します[42-44]。"
        ],

    },
    "X8": {
        "jp_name": "窓配置分布",
        "keywords": [
            "日射の空間バランス", "通風・換気経路", "方位別の熱負荷の偏り",
            "室内日射分布 (Interior Solar Distribution)", "昼光利用シミュレーション"
            "「FullInteriorAndExterior」オプションを使用すると、窓から入った直達日射が室内のどの表面にどれだけ当たるかを、窓の形状や太陽位置を基に投影して計算します[45]。SplitFlux法を用いた昼光計算が行われます[46]。窓からの直接光と、壁・床・天井で反射した間接光の寄与を計算して「昼光率（Daylight factor）」を求め、設定された照度（ルクス）を満たすように人工照明の電力を自動的に削減する制御をシミュレーションします[47, 48]。グレア（まぶしさ）が許容値を超えた場合には、自動的にブラインドなどの日よけを閉じる制御も組み込まれています[49]。"
        ],
    }
}


# async def read_shap_from_context(tool_context: ToolContext) -> str:
def read_shap_from_context(tool_context: ToolContext) -> str:
    """
    セッションから最新の SHAP 解析結果を取得し、
    建築環境工学の専門知見を交えた考察レポートを生成する。

    Parameters
    ----------
    tool_context : ToolContext
        ADK の実行コンテキスト。
        session.state["latest_shap_data"] を参照するために必須。

    Returns
    -------
    str
        SHAP解析結果があれば詳細レポート文字列。
        無ければ「先にSHAP解析を実行してください」という案内。
        例外時はエラーメッセージ。

    補足
    ----
    本来は
        feature_domain_knowledge
    を参照して各特徴量の説明を作る意図です。
    """
    try:
        # セッションから SHAP 数値データを取得
        shap_data = tool_context.session.state.get("latest_shap_data")
        if not shap_data:
            return "解析履歴が見つかりません。先にSHAP解析を実行してください。"

        # 絶対値が大きい順に並び替え = 影響度順
        sorted_shap = sorted(shap_data.items(), key=lambda x: abs(x[1]), reverse=True)

        report_lines = ["### 【専門知見に基づくSHAP解析考察レポート】\n"]
        report_lines.append("最新の予測結果に対し、影響が大きかった因子とその工学的背景は以下の通りです：\n")

        for feat_id, val in sorted_shap:
            # 注意:
            # 元コードでは FEATURE_KNOWLEDGE / knowledge['name'] を参照している
            # ため、実体の辞書名との不整合がある可能性があります。
            knowledge = FEATURE_KNOWLEDGE.get(feat_id, {"name": "不明な変数", "keywords": []})
            effect_dir = "上昇 📈" if val > 0 else "低下 📉"
            keywords_str = "、".join(knowledge["keywords"])

            report_lines.append(
                f"- **{feat_id} ({knowledge['name']})**: 寄与度 {val:.4f} ({effect_dir})\n"
                f"  - **工学的考察**: この因子の変化は、EnergyPlusの計算モデルにおいて「{keywords_str}」に関連しています。 "
                f"このパターンの影響度は、建物全体の熱収支や環境負荷のバランスにおいて重要な役割を果たしています。\n"
            )

        top_feat = sorted_shap[0][0]
        report_lines.append(f"\n**結論**: 今回の予測において最も支配的だったのは **{top_feat}** でした。")
        report_lines.append("この因子の物理的特性が、現在のエネルギー負荷設計における主要な改善ポイント、あるいは特徴的な現象を示唆しています。")

        return "\n".join(report_lines)

    except Exception as e:
        return f"レポートの生成中にエラーが発生しました: {str(e)}"

# ▲END
