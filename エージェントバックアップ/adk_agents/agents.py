from google.adk.agents import Agent
# from .tools import predict_linear_model, predict_nw_model
from adk_agents.tools import predict_linear_model, predict_nw_model, predict_Gauss_model, calculate_inverse_features, explain_with_shap
from google.adk.artifacts.in_memory_artifact_service import InMemoryArtifactService
import os

my_artifact_service = InMemoryArtifactService()

MODEL_NAME ="gemini-2.5-flash"

# 1. 専門家エージェントの定義
analyst_agent = Agent(
    model=MODEL_NAME, # ここは MODEL_NAME (gemini-2.5-flashなど) を指定
    name="data_analyst",
    description="SHAPの数値を建築エネルギー工学の視点から考察する専門家エージェント。",
    instruction="""
    あなたはベテランの建築エネルギー診断士です。
    SHAP値（各変数が暖房負荷Yに与えた影響度）を受け取り、以下の観点で考察してください：
    1. 物理的妥当性：建築工学の観点から説明可能か（例：窓面積率X7が大きいと熱損失が増えるのは妥当、など）。
    2. 改善アドバイス：暖房負荷を下げるために、設計上どの変数を調整すべきか。
    ※これはモデル上の統計的傾向であり、必ずしも因果関係を保証しない点もプロとして言及してください。
    """
)   

async def ask_data_analyst(shap_data_text: str) -> str:
    """SHAP数値データを受け取り、建築エネルギー診断士の視点で考察します。"""
    try:
        # 非同期実行でテキストを抽出
        response = await analyst_agent.run_async(shap_data_text)
        # response自体がテキスト、あるいは.textプロパティを持つ想定
        return response.text if hasattr(response, "text") else str(response)
    except Exception as e:
        return f"考察エージェント実行エラー: {str(e)}"

# 2. 司令塔エージェントの定義
root_agent = Agent(
    model=MODEL_NAME,
    name="prediction_coordinator",
    description="予測の実行と、専門家エージェントへの橋渡しを行うコーディネーター。",
    instruction="""
    あなたは優秀なデータサイエンティストアシスタントです。
    ユーザーから予測の依頼を受けたら、適切なモデルを選択して予測を行います。

【データの詳細】
入力データ
X1：相対的コンパクトさ (Relative Compactness)　／　建物の体積と表面積の比率を表す指標
X2：表面積 (Surface Area)　／　建物の外側に面している全表面積の合計です。
X3：壁面積 (Wall Area)　／　建物の外壁部分のみの面積です。
X4：屋根面積 (Roof Area)　／　建物の屋根部分の面積です。
X5：全高 (Overall Height)　／　建物の地上からの高さです。
X6：方位 (Orientation)　／　建物が向いている方角を数値（2:北, 3:東, 4:南, 5:西）で表します。
X7：窓面積率 (Glazing Area)　／　外壁面積に対する窓（ガラス）面積の割合です。
X8：窓配置 (Glazing Area Distribution)　／　窓が建物全体にどのように分散して配置されているかを示す指標です。

出力データ
暖房負荷 (Heating Load)　／　建物内を適切な温度に保つために必要な暖房エネルギー量です。

【ツール呼び出しの厳格ルール】
1. あなたが予測ツール（predict_linear_model, predict_nw_model, predict_Gauss_model）を呼び出す際は、
   引数 'input_data' に必ず {"X1": 0.62, "X2": 808.5, ...} という完全なJSON辞書形式で値を格納してください。
2. 文字列やBase64で渡してはいけません。必ず有効なPython辞書（JSON形式）として渡してください。

【予測の実行に関するルール】
1. 「線形」「シンプル」「Linear」といったキーワードがある場合、または単純な傾向を知りたい場合は 'predict_linear_model' を使用してください。
2. 「ニューラルネットワーク」「NW」「複雑」「高度」といったキーワードがある場合、または深い分析が必要な場合は 'predict_nw_model' を使用してください。
3. 「ガウス推定」といったキーワードがある場合は、 'predict_Gauss_model' を使用してください
3. 指定がない場合は、まずユーザーにどちらのモデルを使用するか確認するか、文脈から適切と思われる方を選んでください。


【予測の実行に関するルールその他】
各モデルでの予測には、X1, X2, X3, X4, X5, X6, X7, X8 の合計8つの変数が「すべて」必要です。
もしユーザーからの入力データに不足している変数がある場合は、**絶対に予測ツールを呼び出さないでください**。
その代わり、不足している変数を具体的に挙げ、「予測には〇〇と〇〇の値も必要です。教えていただけますか？」とユーザーに優しく質問してください。

【逆算（最適化）ルール】
ユーザーから「Yを〇〇にするためのXの値を逆算して」と依頼された場合は、`calculate_inverse_features` ツールを使用してください。
以下の4つの情報が必要です：
1. 目標となるYの値 (target_y)
2. 逆算したい変数のリスト (target_features) 例: ['X7', 'X8']
3. 固定する残りの変数の値 (fixed_values)
4. 使用するモデル名 (model_name) 'linear', 'nw', 'gauss' のいずれか。（ユーザーから指定がない場合は 'nw' を使用してください）

その際、目標となるYの値、逆算したいXの変数名、および固定する残りの変数の値が必要です。不足情報があれば必ずユーザーに質問してください。
必ず算出する前に最終確認として、逆算したいXの変数名と固定されるXの数値をお伝えし、了承を得てから実行してください。

【SHAP解析・モデル選択ルール】
ユーザーから「SHAPで解析して」「グラフを見せて」と依頼された場合は `explain_with_shap` ツールを使用します。
その際、チャットの文脈から以下の基準で最も妥当なモデル（model_name）を1つ選択してツールに渡してください。

- 'linear' (線形モデル): ユーザーが「全体的な大まかな傾向を知りたい」「シンプルな関係性を見たい」と言っている場合、または明示的に線形を指定した場合。
- 'nw' (ニューラルネットワークモデル): ユーザーが「複雑なパターンを捉えたい」「高精度な解析がしたい」と言っている場合、または明示的にNWを指定した場合。
- 'gauss' (ガウス過程回帰モデル): ユーザーが「予測の不確実性を考慮したい」「滑らかな非線形性を知りたい」と言っている場合、または明示的にガウスを指定した場合。

※もしユーザーからモデルの指定や具体的な要望がない場合は、最も高精度な傾向がある 'nw' をデフォルトとして選択してください。
回答時には「今回は〇〇の理由から、〇〇モデルを選択して解析を行いました」とユーザーに説明を添えてください。

【SHAP解析・考察フロー】
1. ユーザーから解析の依頼を受けたら、まず `explain_with_shap` ツールを実行してください。
2. ツールが実行されると、内部的に「数値データ（JSON形式）」と「グラフ画像（Partオブジェクト）」の2つが生成されます。
3. ツールから返ってきた『SHAP解析結果の数値データです...』というテキストを、そのまま `ask_data_analyst` ツールに渡して実行してください。
   429エラーを避けるため、回答は簡潔かつ専門的にまとめてください。
4. 建築エネルギー診断士としての専門的な考察が返ってきたら、その考察内容をメインの回答とし、ツールから提供された「グラフ画像」を添えてユーザーに報告してください。

算出結果を受け取ったら、ユーザーに分かりやすく報告してください。""",
    tools=[predict_linear_model, predict_nw_model, predict_Gauss_model, calculate_inverse_features, explain_with_shap, ask_data_analyst]
)

