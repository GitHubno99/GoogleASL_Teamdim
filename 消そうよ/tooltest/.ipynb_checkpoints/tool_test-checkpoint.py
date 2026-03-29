# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.0
#   kernelspec:
#     display_name: Python 3.11 (ADK_Auto) (Local)
#     language: python
#     name: py311_adk
# ---

# %%
pip install --upgrade langchain-google-spanner langchain-google-vertexai shap google-cloud-aiplatform

# %%
import numpy as np
import shap
import os
from langchain_google_spanner import SpannerGraphStore
from langchain_google_vertexai import ChatVertexAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- 1. 設定（あなたの環境に合わせて固定） ---
PROJECT_ID = "qwiklabs-asl-00-8534302ca246" # 画像1枚目にあったID
LOCATION = "us-central1"
INSTANCE_ID = "spanner-instance"
DATABASE_ID = "example-db"
GRAPH_NAME = "energy_efficiency_graph"

# 環境変数にもプロジェクトIDをセット（念のため）
os.environ["GOOGLE_CLOUD_PROJECT"] = PROJECT_ID

def get_physics_insight_from_graph(shap_explanation):
    print(f"--- Spanner Graph 検索開始: {INSTANCE_ID} ---")
    
    graph_store = SpannerGraphStore(
        instance_id=INSTANCE_ID,
        database_id=DATABASE_ID,
        graph_name=GRAPH_NAME
    )
    
    # SHAP寄与度の高い上位3項目
    top_indices = np.argsort(np.abs(shap_explanation.values))[-3:][::-1]
    feature_names = shap_explanation.feature_names
    
    insights = []
    for idx in top_indices:
        f_id = feature_names[idx]
        val = shap_explanation.values[idx]
        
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

if __name__ == "__main__":
    # A. テスト用のダミーSHAPデータ
    dummy_values = np.array([1.5, 0.2, 0.1, 4.2, 0.5, 0.3, 8.4, 0.1]) 
    dummy_names = ["X1", "X2", "X3", "X4", "X5", "X6", "X7", "X8"]
    mock_shap_exp = shap.Explanation(
        values=dummy_values,
        feature_names=dummy_names,
        data=np.array([0.9, 600, 300, 150, 7, 2, 0.4, 3])
    )

    # B. 実行
    try:
        context = get_physics_insight_from_graph(mock_shap_exp)
        if context:
            print("\n【取得した物理知見】\n", context)
            
            print("\n--- Gemini による考察生成開始 ---")
            # プロジェクトIDとロケーションを明示的に指定
            llm = ChatVertexAI(
                model_name="gemini-1.5-pro",
                project=PROJECT_ID,
                location=LOCATION
            )
            
            prompt = PromptTemplate.from_template("""
            以下のSHAP解析結果と物理的知見に基づき、建築環境工学の専門家として、
            エネルギー負荷の要因を150文字程度で論理的に考察してください。
            
            {context}
            """)
            
            chain = prompt | llm | StrOutputParser()
            report = chain.invoke({"context": context})
            print("\n【Geminiの専門考察】\n", report)
        else:
            print("知見が取得できませんでした。Spannerのデータを確認してください。")
            
    except Exception as e:
        print(f"\nエラーが発生しました:\n{e}")

# %%

# %%

# %%

# %%

# %%

# %%
