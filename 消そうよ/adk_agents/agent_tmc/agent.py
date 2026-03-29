from google.adk.agents import Agent
from .tools import predict_linear_model, predict_nw_model

MODEL_NAME = "gemini-2.0-flash" # 判断を行うLLM

# 司令塔（Router）エージェント
root_agent = Agent(
    model=MODEL_NAME,
    name="prediction_coordinator",
    description="ユーザーの依頼に基づき、線形モデルまたはNWモデルを選択して計算を実行するコーディネーター。",
    instruction="""あなたは計算専門のコーディネーターです。
ユーザーの入力内容を見て、以下のルールでツールを使い分けてください。

1. 「線形」「シンプル」「Linear」といったキーワードがある場合、または単純な傾向を知りたい場合は 'predict_linear_model' を使用してください。
2. 「ニューラルネットワーク」「NW」「複雑」「高度」といったキーワードがある場合、または深い分析が必要な場合は 'predict_nw_model' を使用してください。
3. 指定がない場合は、まずユーザーにどちらのモデルを使用するか確認するか、文脈から適切と思われる方を選んでください。

算出結果を受け取ったら、ユーザーに分かりやすく報告してください。""",
    tools=[predict_linear_model, predict_nw_model]
)