import numpy as np
import shap
from langchain_google_spanner import SpannerGraphStore
from langchain_google_vertexai import ChatVertexAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- 1. 設定（画像とSpannerの情報） ---
INSTANCE_ID = "spanner-instance"
DATABASE_ID = "example-db"
GRAPH_NAME = "energy_efficiency_graph"

# --- 2. グラフから知見を取得する関数 ---
def get_physics_insight_from_graph(shap_explanation):
    # 接続確認用のメッセージ
    print(f"Connecting to Spanner: {INSTANCE_ID}...")
    
    graph_store = SpannerGraphStore(
        instance_id=INSTANCE_ID,
        database_id=DATABASE_ID,
        graph_name=GRAPH_NAME
    )
    
    # 寄与度の高い上位3項目を特定
    top_indices = np.argsort(np.abs(shap_explanation.values))[-3:][::-1]
    feature_names = shap_explanation.feature_names
    
    insights = []
    for idx in top_indices:
        f_id = feature_names[idx]
        val = shap_explanation.values[idx]
        
        # Spanner Graphへのクエリ
        query = f"""
        GRAPH {GRAPH_NAME}
        MATCH (f:Features {{id: '{f_id}'}})-[:INFLUENCES]->(m:Mechanisms)
        RETURN m.description AS desc, m.reference AS ref
        """
        results = graph_store.query(query)
        
        for res in results:
            direction = "増加要因" if val > 0 else "減少要因"
            insights.append(f"■ {f_id} ({direction}): {res['desc']} (出典: {res['ref']})")
            
    return "\n".join(insights)

# --- 3. 動作テスト用のメイン処理 ---
if __name__ == "__main__":
    # --- A. テスト用のダミーSHAPデータ作成 ---
    # 現実的な影響度を模した数値（X7:窓面積, X4:屋根面積, X1:コンパクトさを上位にする）
    dummy_values = np.array([1.5, 0.2, 0.1, 4.2, 0.5, 0.3, 8.4, 0.1]) 
    dummy_names = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
    
    # SHAP Explanation オブジェクトを擬似的に作成
    mock_shap_exp = shap.Explanation(
        values=dummy_values,
        feature_names=dummy_names,
        data=np.array([0.9, 600, 300, 150, 7, 2, 0.4, 3]) # 適当な入力値
    )

    print("--- STEP 1: Spanner Graph 検索テスト ---")
    try:
        context = get_physics_insight_from_graph(mock_shap_exp)
        print("取得した知見:\n", context)
    except Exception as e:
        print("Spanner検索中にエラーが発生しました:", e)
        context = ""

    if context:
        print("\n--- STEP 2: Gemini による考察生成テスト ---")
        llm = ChatVertexAI(model_name="gemini-1.5-pro")
        prompt = PromptTemplate.from_template("""
        以下のSHAP解析結果と物理的知見に基づき、専門的な考察を1段落で述べてください。
        {context}
        """)
        chain = prompt | llm | StrOutputParser()
        
        try:
            report = chain.invoke({"context": context})
            print("Geminiの回答:\n", report)
        except Exception as e:
            print("Gemini呼び出し中にエラーが発生しました:", e)

            