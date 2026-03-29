from google.cloud import aiplatform

# プロジェクト情報
PROJECT_ID = "qwiklabs-asl-00-8534302ca246"
LOCATION = "us-central1"
ENDPOINT_ID_LINEAR = "1142366742736011264"
ENDPOINT_ID_NW = "199495939499491328"

def _predict_vertex(endpoint_id: str, instances: list) -> str:
    """Vertex AI エンドポイントへの共通予測関数"""
    aiplatform.init(project=PROJECT_ID, location=LOCATION)
    endpoint = aiplatform.Endpoint(endpoint_id)
    
    # 予測の実行
    response = endpoint.predict(instances=instances)
    return str(response.predictions)

def predict_linear_model(input_data: str) -> str:
    """
    線形モデル（Linear Model）を使用して数値を算出します。
    シンプルな傾向分析や、線形回帰が必要な場合に使用します。
    """
    print(f"--- Tool: Calling Linear Model (Endpoint: {ENDPOINT_ID_LINEAR}) ---")
    # input_data はモデルの期待する形式（リストや辞書）に整形が必要な場合があります
    instances = [{"data": input_data}] 
    result = _predict_vertex(ENDPOINT_ID_LINEAR, instances)
    return f"線形モデルによる算出結果: {result}"

def predict_nw_model(input_data: str) -> str:
    """
    ニューラルネットワーク（NW）モデルを使用して数値を算出します。
    複雑なパターン認識や、高度な非線形計算が必要な場合に使用します。
    """
    print(f"--- Tool: Calling NW Model (Endpoint: {ENDPOINT_ID_NW}) ---")
    instances = [{"data": input_data}]
    result = _predict_vertex(ENDPOINT_ID_NW, instances)
    return f"ニューラルネットワークによる算出結果: {result}"